"""FastAPI application and Binary WebSocket streaming server for AeroLab."""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.geometry.shapes_2d import PresetConfig, parse_naca4_code
from app.protocol import encode_field_u8, encode_obstacle_u8
from app.runtime import RuntimeInfo, get_runtime_info, init_taichi
from app.solvers import BaseSolver, DemoGpuSolver, Lbm2DSolver

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


def _build_solver(name: str, width: int = 384, height: int = 192) -> BaseSolver:
    if name == "demo_gpu":
        return DemoGpuSolver(width=width, height=height)
    solver = Lbm2DSolver(width=width, height=height)
    # Pre-warm Metal shaders & seed initial boundary layer
    solver.step(substeps=12)
    return solver


class SimulationSession:
    """Per-connection simulation controller wrapping a solver instance."""

    def __init__(self, solver: BaseSolver, runtime: RuntimeInfo) -> None:
        self.solver = solver
        self.runtime = runtime
        self.active_field: str = solver.supported_fields[0].name
        self.paused: bool = False
        self.target_fps: int = 60
        self.substeps: int = 8 if isinstance(solver, Lbm2DSolver) else 1
        self.seq: int = 0
        self.lock = asyncio.Lock()
        self.needs_obstacle_sync: bool = True
        self.needs_single_frame: bool = True

    def build_state_payload(self) -> dict[str, Any]:
        return {
            "active_field": self.active_field,
            "paused": self.paused,
            "target_fps": self.target_fps,
            "substeps": self.substeps,
            "params": self.solver.get_params(),
        }

    def build_hello(self) -> dict[str, Any]:
        return {
            "type": "hello",
            "protocol_version": 1,
            "stage": 2,
            "runtime": {
                "arch": self.runtime.arch,
                "device_label": self.runtime.device_label,
                "is_gpu": self.runtime.is_gpu,
                "taichi_version": self.runtime.taichi_version,
                "python_version": self.runtime.python_version,
                "machine": self.runtime.machine,
            },
            "solver": self.solver.get_info(),
            "state": self.build_state_payload(),
        }


def create_app(default_solver_name: str = "lbm_2d") -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime = init_taichi()
        app.state.runtime = runtime
        app.state.default_solver = _build_solver(default_solver_name, width=384, height=192)
        yield

    app = FastAPI(
        title="AeroLab Simulation Server",
        version="0.2.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        runtime = getattr(app.state, "runtime", None) or get_runtime_info()
        solver: BaseSolver | None = getattr(app.state, "default_solver", None)
        return {
            "status": "ok",
            "stage": 2,
            "runtime": {
                "arch": runtime.arch,
                "device_label": runtime.device_label,
                "is_gpu": runtime.is_gpu,
                "taichi_version": runtime.taichi_version,
                "python_version": runtime.python_version,
                "machine": runtime.machine,
            },
            "solver": solver.get_info() if solver else None,
        }

    @app.websocket("/ws/sim")
    async def simulation_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        runtime = getattr(app.state, "runtime", None) or get_runtime_info()
        solver: BaseSolver = getattr(app.state, "default_solver", None) or _build_solver(
            default_solver_name, width=384, height=192
        )
        session = SimulationSession(solver=solver, runtime=runtime)

        await websocket.send_json(session.build_hello())

        async def send_obstacle_if_needed() -> None:
            if not session.needs_obstacle_sync:
                return
            mask = session.solver.get_obstacle_mask()
            session.seq += 1
            frame = encode_obstacle_u8(
                mask,
                step=session.solver.step_count,
                seq=session.seq,
            )
            await websocket.send_bytes(frame)
            session.needs_obstacle_sync = False

        async def send_current_field(compute_ms: float) -> tuple[int, float]:
            t_enc = time.perf_counter()
            field = session.solver.get_field(session.active_field)
            assert field.data_u8 is not None
            session.seq += 1
            payload = encode_field_u8(
                field.data_u8,
                step=session.solver.step_count,
                field_id=field.field_id,
                min_val=field.min_val,
                max_val=field.max_val,
                compute_ms=compute_ms,
                seq=session.seq,
            )
            encode_ms = (time.perf_counter() - t_enc) * 1000.0
            await websocket.send_bytes(payload)
            return len(payload), encode_ms

        async def receiver_loop() -> None:
            while True:
                raw_text = await websocket.receive_text()
                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError:
                    continue

                msg_type = msg.get("type")

                if msg_type == "ping":
                    await websocket.send_json(
                        {
                            "type": "pong",
                            "client_ts": msg.get("client_ts"),
                            "server_ts": time.time() * 1000.0,
                        }
                    )
                    continue

                if msg_type == "probe":
                    x = int(msg.get("x", 0))
                    y = int(msg.get("y", 0))
                    async with session.lock:
                        sample = session.solver.probe(x, y)
                    await websocket.send_json({"type": "probe_result", "data": sample})
                    continue

                async with session.lock:
                    if msg_type == "set_params":
                        params = msg.get("params") or {}
                        if "paused" in params:
                            session.paused = bool(params["paused"])
                        if "active_field" in params:
                            candidate = str(params["active_field"])
                            valid_names = {f.name for f in session.solver.supported_fields}
                            if candidate in valid_names:
                                session.active_field = candidate
                                session.needs_single_frame = True
                        if "target_fps" in params:
                            session.target_fps = max(10, min(120, int(params["target_fps"])))
                        if "substeps" in params:
                            session.substeps = max(1, min(32, int(params["substeps"])))
                        old_radius = session.solver.get_params().get("radius_ratio")
                        updated = session.solver.set_params(params)
                        if updated.get("radius_ratio") != old_radius:
                            session.needs_obstacle_sync = True
                            if session.paused:
                                session.solver.step(substeps=1)
                        session.needs_single_frame = True
                        await websocket.send_json(
                            {
                                "type": "state_ack",
                                "state": session.build_state_payload(),
                            }
                        )

                    elif msg_type == "brush":
                        if isinstance(session.solver, Lbm2DSolver):
                            session.solver.paint_stroke(
                                x0=float(msg.get("x0", 0.0)),
                                y0=float(msg.get("y0", 0.0)),
                                x1=float(msg.get("x1", 0.0)),
                                y1=float(msg.get("y1", 0.0)),
                                radius=float(msg.get("radius", 6.0)),
                                erase=bool(msg.get("erase", False)),
                            )
                            session.needs_obstacle_sync = True
                            session.needs_single_frame = True

                    elif msg_type == "set_preset":
                        if isinstance(session.solver, Lbm2DSolver):
                            cur = session.solver.get_params()
                            raw_code = str(msg.get("naca_code", cur.get("naca_code", "2412")))
                            _, _, _, clean_code = parse_naca4_code(raw_code)
                            cfg = PresetConfig(
                                preset=str(msg.get("preset", cur.get("preset", "cylinder"))),
                                naca_code=clean_code,
                                aoa_deg=float(msg.get("aoa_deg", cur.get("aoa_deg", 0.0))),
                                size_ratio=float(
                                    msg.get("size_ratio", cur.get("size_ratio", 0.22))
                                ),
                            )
                            reset_flow = bool(msg.get("reset_flow", False))
                            session.solver.apply_preset(cfg, reset_flow=reset_flow)
                            session.needs_obstacle_sync = True
                            session.needs_single_frame = True
                            await websocket.send_json(
                                {
                                    "type": "state_ack",
                                    "state": session.build_state_payload(),
                                }
                            )

                    elif msg_type == "clear_obstacles":
                        if isinstance(session.solver, Lbm2DSolver):
                            session.solver.clear_obstacles()
                            session.needs_obstacle_sync = True
                            session.needs_single_frame = True
                            await websocket.send_json(
                                {
                                    "type": "state_ack",
                                    "state": session.build_state_payload(),
                                }
                            )

                    elif msg_type == "resize":
                        width = int(msg.get("width", session.solver.width))
                        height = int(msg.get("height", session.solver.height))
                        session.solver.resize(width, height)
                        session.needs_obstacle_sync = True
                        session.needs_single_frame = True
                        await websocket.send_json(session.build_hello())

                    elif msg_type == "reset":
                        session.solver.reset()
                        session.needs_obstacle_sync = True
                        session.needs_single_frame = True

                    elif msg_type == "step_once":
                        session.paused = True
                        compute_ms = session.solver.step(substeps=session.substeps)
                        await send_obstacle_if_needed()
                        await send_current_field(compute_ms)

        async def streamer_loop() -> None:
            last_telemetry_ts = time.perf_counter()
            frames_in_window = 0
            compute_ms_acc = 0.0
            encode_ms_acc = 0.0
            last_frame_bytes = 0

            while True:
                loop_start = time.perf_counter()
                did_send = False
                compute_ms = 0.0
                encode_ms = 0.0

                async with session.lock:
                    if session.needs_obstacle_sync:
                        await send_obstacle_if_needed()

                    if not session.paused:
                        compute_ms = session.solver.step(substeps=session.substeps)
                        last_frame_bytes, encode_ms = await send_current_field(compute_ms)
                        session.needs_single_frame = False
                        did_send = True
                    elif session.needs_single_frame:
                        last_frame_bytes, encode_ms = await send_current_field(0.0)
                        session.needs_single_frame = False
                        did_send = True

                if did_send:
                    frames_in_window += 1
                    compute_ms_acc += compute_ms
                    encode_ms_acc += encode_ms

                now = time.perf_counter()
                elapsed_tel = now - last_telemetry_ts
                if elapsed_tel >= 0.25:
                    denom = max(frames_in_window, 1)
                    server_fps = frames_in_window / elapsed_tel if not session.paused else 0.0
                    avg_compute = compute_ms_acc / denom
                    avg_encode = encode_ms_acc / denom
                    async with session.lock:
                        metrics = session.solver.get_metrics()
                        step_count = session.solver.step_count
                        grid = [session.solver.width, session.solver.height]
                    await websocket.send_json(
                        {
                            "type": "telemetry",
                            "step": step_count,
                            "grid": grid,
                            "paused": session.paused,
                            "active_field": session.active_field,
                            "server_fps": round(server_fps, 1),
                            "compute_ms": round(avg_compute, 3),
                            "encode_ms": round(avg_encode, 3),
                            "frame_bytes": last_frame_bytes,
                            "metrics": metrics,
                        }
                    )
                    last_telemetry_ts = now
                    frames_in_window = 0
                    compute_ms_acc = 0.0
                    encode_ms_acc = 0.0

                frame_budget = 1.0 / max(session.target_fps, 10)
                if session.paused:
                    await asyncio.sleep(0.03)
                else:
                    sleep_for = frame_budget - (time.perf_counter() - loop_start)
                    if sleep_for > 0.0005:
                        await asyncio.sleep(sleep_for)
                    else:
                        await asyncio.sleep(0)

        recv_task = asyncio.create_task(receiver_loop())
        stream_task = asyncio.create_task(streamer_loop())
        try:
            done, pending = await asyncio.wait(
                {recv_task, stream_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
            for task in done:
                exc = task.exception()
                if exc and not isinstance(exc, WebSocketDisconnect):
                    raise exc
        except WebSocketDisconnect:
            pass
        finally:
            for task in (recv_task, stream_task):
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

    # Serve compiled frontend bundle when available (for unified `python run.py` launch)
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        index_html = FRONTEND_DIST / "index.html"
        if index_html.is_file():
            candidate = (FRONTEND_DIST / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and FRONTEND_DIST.resolve() in candidate.parents
            ):
                return FileResponse(candidate)
            return FileResponse(index_html)
        return {
            "service": "AeroLab Backend",
            "status": "running",
            "hint": "Frontend bundle not built yet. Run Vite dev server or `npm run build` in frontend/.",
        }

    return app


app = create_app()
