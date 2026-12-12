"""FastAPI application and Binary WebSocket streaming server for AeroLab."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import struct
import time
from collections import deque
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np

from app.export_vtk import build_vtk_image_data_vti
from app.geometry.shapes_2d import PresetConfig, parse_naca4_code
from app.geometry.shapes_3d import Preset3DConfig
from app.geometry.voxelizer_3d import (
    build_preset_display_mesh_3d,
    extract_obstacle_surface_mesh,
    voxelize_mesh_bytes,
)
from app.protocol import (
    encode_field_u8,
    encode_obstacle_u8,
    encode_particles_f32,
    encode_surface_u8,
)
from app.runtime import RuntimeInfo, get_runtime_info, init_taichi
from app.solvers import (
    BaseSolver,
    Lbm2DSolver,
    Lbm3DSolver,
    Panel2DSolver,
    StableFluids2DSolver,
    StableFluids3DSolver,
    create_solver,
    list_available_solvers,
)
from app.units import (
    FLUID_PRESETS_SI,
    EngineeringConfig,
    UnitMapping,
    compute_unit_mapping,
    sanitize_engineering_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


def estimate_strouhal(
    history: list[dict[str, Any]],
    *,
    char_length_m: float,
    u_si: float,
) -> float | None:
    """Estimate Strouhal number St = f * L / U via Hann-windowed FFT of Cl(t)."""
    if len(history) < 24 or u_si <= 1e-9 or char_length_m <= 1e-9:
        return None
    tail = history[-240:]
    t_vals = np.array([float(pt["t_s"]) for pt in tail], dtype=np.float64)
    cl_vals = np.array([float(pt["cl"]) for pt in tail], dtype=np.float64)

    duration = float(t_vals[-1] - t_vals[0])
    if duration <= 1e-9:
        return None
    amp = float(cl_vals.max() - cl_vals.min())
    if amp < 0.06:
        return None

    # Resample onto a uniform grid to handle variable wall-clock telemetry cadence
    n = len(tail)
    t_uni = np.linspace(t_vals[0], t_vals[-1], n)
    sig = np.interp(t_uni, t_vals, cl_vals)
    sig = sig - float(sig.mean())
    dt = duration / max(n - 1, 1)

    window = np.hanning(n)
    spec = np.abs(np.fft.rfft(sig * window))
    freqs = np.fft.rfftfreq(n, d=dt)

    # Restrict search to physically plausible shedding Strouhal band [0.05, 0.45]
    st_grid = (freqs * char_length_m) / u_si
    band = (st_grid >= 0.05) & (st_grid <= 0.45)
    if not np.any(band):
        return None

    band_idx = np.where(band)[0]
    peak_local = int(np.argmax(spec[band_idx]))
    peak_idx = int(band_idx[peak_local])

    # Parabolic interpolation around FFT bin peak for sub-bin frequency precision
    peak_freq = float(freqs[peak_idx])
    if 0 < peak_idx < len(spec) - 1:
        y0, y1, y2 = float(spec[peak_idx - 1]), float(spec[peak_idx]), float(spec[peak_idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            df = float(freqs[1] - freqs[0])
            peak_freq = float(freqs[peak_idx] + np.clip(delta, -0.5, 0.5) * df)

    st = (peak_freq * char_length_m) / u_si
    return round(st, 4) if 0.04 < st < 0.50 else None


class SimulationSession:
    """Per-connection simulation controller with sandbox & SI engineering modes."""

    def __init__(
        self,
        solver: BaseSolver,
        runtime: RuntimeInfo,
        *,
        lock: asyncio.Lock | None = None,
    ) -> None:
        self.solver = solver
        self.runtime = runtime
        self.active_field: str = solver.supported_fields[0].name
        self.paused: bool = False
        self.target_fps: int = 60
        self.substeps: int = solver.default_substeps
        self.seq: int = 0
        self.lock = lock if lock is not None else asyncio.Lock()
        self.needs_obstacle_sync: bool = True
        self.needs_single_frame: bool = True
        self.needs_telemetry_push: bool = True
        self.has_custom_brush: bool = False

        # Stage 4: Global Mode & SI Engineering state
        self.mode: str = "sandbox"  # "sandbox" | "engineering"
        self.eng_config: EngineeringConfig = EngineeringConfig()
        self.last_grid_2d: tuple[int, int] = (384, 192)
        self.last_grid_3d: tuple[int, int, int] = (96, 48, 48)
        self.last_preset_2d: PresetConfig = PresetConfig()
        self.last_preset_3d: Preset3DConfig = Preset3DConfig()
        self.custom_mesh_bytes: bytes | None = None
        self.custom_mesh_name: str | None = None
        self.mesh_version: int = 1
        self.stream_particles_3d: bool = True
        self.surface_mode: str = "cp"  # "cp" | "speed" | "solid"
        self.display_mesh_pos: np.ndarray | None = None
        self.display_mesh_norm: np.ndarray | None = None
        self._last_metrics_step: int = -1
        self._last_surface_step: int = -1
        self._last_surface_mode: str = ""
        self.unit_mapping: UnitMapping = self._recompute_units()
        self.history: deque[dict[str, Any]] = deque(maxlen=360)
        self.last_metrics: dict[str, Any] = {}
        if isinstance(self.solver, (Lbm3DSolver, StableFluids3DSolver)):
            self.sync_display_mesh_to_3d_solver()

    def sync_display_mesh_to_3d_solver(
        self,
        *,
        custom_pos: np.ndarray | None = None,
        custom_norm: np.ndarray | None = None,
    ) -> None:
        """Build or attach smooth CAD/STL display mesh and upload vertices to GPU for surface Cp."""
        if not isinstance(self.solver, (Lbm3DSolver, StableFluids3DSolver)):
            self.display_mesh_pos = None
            self.display_mesh_norm = None
            return
        if custom_pos is not None and custom_norm is not None:
            pos, norm = custom_pos, custom_norm
        else:
            cfg3 = self.solver.get_preset_3d_config()
            pos, norm = build_preset_display_mesh_3d(
                self.solver.width,
                self.solver.height,
                self.solver.depth,
                cfg3,
            )
        self.display_mesh_pos = pos
        self.display_mesh_norm = norm
        self.solver.set_display_mesh(pos, norm)
        self._last_surface_step = -1

    def apply_custom_mesh_to_3d_solver(self, *, reset_flow: bool = True) -> dict[str, Any]:
        """Re-voxelize cached uploaded STL/OBJ mesh into the active 3D solver."""
        if self.custom_mesh_bytes is None or self.custom_mesh_name is None:
            raise ValueError("No custom 3D mesh uploaded.")
        if not isinstance(self.solver, (Lbm3DSolver, StableFluids3DSolver)):
            raise ValueError("Active solver is not 3D.")

        cfg = self.last_preset_3d
        geom = voxelize_mesh_bytes(
            self.custom_mesh_bytes,
            self.custom_mesh_name,
            self.solver.width,
            self.solver.height,
            self.solver.depth,
            pitch_deg=cfg.pitch_deg,
            yaw_deg=cfg.yaw_deg,
            roll_deg=cfg.roll_deg,
            size_ratio=cfg.size_ratio,
        )
        self.solver._preset_cfg = Preset3DConfig(
            preset="custom_mesh",
            naca_code=cfg.naca_code,
            pitch_deg=cfg.pitch_deg,
            yaw_deg=cfg.yaw_deg,
            roll_deg=cfg.roll_deg,
            size_ratio=cfg.size_ratio,
            span_ratio=cfg.span_ratio,
        )
        self.last_preset_3d = self.solver._preset_cfg
        self.solver.set_obstacle_3d(
            geom.mask,
            char_length=geom.char_length,
            ref_area=geom.ref_area,
            reset_flow=reset_flow,
        )
        self.sync_display_mesh_to_3d_solver(
            custom_pos=geom.display_positions,
            custom_norm=geom.display_normals,
        )
        self.history.clear()
        self.mesh_version += 1
        if self.mode == "engineering":
            self.apply_engineering_to_solver(reset_flow=False)
        else:
            self._recompute_units()
        self.needs_obstacle_sync = True
        self.needs_single_frame = True
        self.needs_telemetry_push = True
        return {
            "filename": self.custom_mesh_name,
            "solid_cells": geom.solid_cells,
            "frontal_area": round(geom.frontal_area, 1),
            "ref_area": round(geom.ref_area, 1),
            "char_length": round(geom.char_length, 1),
            "grid": [self.solver.width, self.solver.height, self.solver.depth],
            "mesh_version": self.mesh_version,
        }

    def _char_length_cells(self) -> float:
        return float(getattr(self.solver, "_char_length", max(16.0, 0.22 * self.solver.height)))

    def _ref_area_cells(self) -> float | None:
        val = getattr(self.solver, "_ref_area", None)
        return float(val) if val is not None else None

    def _recompute_units(self) -> UnitMapping:
        self.unit_mapping = compute_unit_mapping(
            self.eng_config,
            char_length_cells=self._char_length_cells(),
            solver_name=self.solver.name,
            ref_area_cells=self._ref_area_cells(),
        )
        return self.unit_mapping

    def apply_engineering_to_solver(self, *, reset_flow: bool = False) -> None:
        """Apply SI-derived lattice u_inlet & viscosity when in engineering mode."""
        mapping = self._recompute_units()
        if self.mode != "engineering":
            return
        if isinstance(
            self.solver,
            (Lbm2DSolver, StableFluids2DSolver, Lbm3DSolver, StableFluids3DSolver),
        ):
            self.solver.set_params(
                {
                    "u_inlet": mapping.u_lat,
                    "viscosity": mapping.nu_lat,
                }
            )
        if reset_flow:
            self.solver.reset()
            self.history.clear()

    def clear_history(self) -> None:
        self.history.clear()

    def set_mode(self, mode: str) -> None:
        normalized = "engineering" if mode == "engineering" else "sandbox"
        if normalized == self.mode:
            return
        self.mode = normalized
        self._recompute_units()
        self.history.clear()
        if self.mode == "engineering":
            self.apply_engineering_to_solver(reset_flow=False)
        else:
            # Restore balanced sandbox defaults so solvers do not stay trapped at extreme SI nu/u_lat
            sandbox_defaults: dict[str, dict[str, float]] = {
                "lbm_2d": {"u_inlet": 0.085, "viscosity": 0.02},
                "lbm_les_2d": {"u_inlet": 0.09, "viscosity": 0.003},
                "stable_2d": {"u_inlet": 1.4, "viscosity": 0.02},
                "lbm_3d": {"u_inlet": 0.08, "viscosity": 0.003},
                "stable_3d": {"u_inlet": 1.2, "viscosity": 0.015},
            }
            defaults = sandbox_defaults.get(self.solver.name)
            if defaults:
                self.solver.set_params(defaults)
                self._recompute_units()
        self.needs_single_frame = True
        self.needs_telemetry_push = True

    def set_engineering(self, raw_cfg: dict[str, Any], *, apply_benchmark: bool = False) -> None:
        self.eng_config = sanitize_engineering_config(raw_cfg, self.eng_config)
        if apply_benchmark and self.eng_config.fluid_preset == "benchmark_re100":
            # Textbook Re = 100 circular cylinder with low channel blockage (D/H = 9%)
            if self.solver.name not in ("lbm_2d", "lbm_les_2d"):
                self.switch_solver("lbm_2d")
            if isinstance(self.solver, Lbm2DSolver):
                self.solver.apply_preset(
                    PresetConfig(
                        preset="cylinder",
                        size_ratio=0.09,
                        center_x_ratio=0.22,
                        center_y_ratio=0.50,
                    ),
                    reset_flow=False,
                )
                self.has_custom_brush = False
                self.needs_obstacle_sync = True

        self._recompute_units()
        self.history.clear()
        if self.mode == "engineering":
            self.apply_engineering_to_solver(reset_flow=apply_benchmark)
        self.needs_single_frame = True
        self.needs_telemetry_push = True

    def switch_solver(self, new_name: str) -> None:
        """Swap the active 2D/3D solver while preserving grid, preset, slice, and mode."""
        if new_name == self.solver.name:
            return

        old_solver = self.solver
        old_dim = old_solver.dimension
        old_field = self.active_field

        # Remember current 2D or 3D geometry & grid state
        old_mask_2d: np.ndarray | None = None
        old_slice_axis = "xy"
        old_slice_pos = 0.50
        if old_dim == 2:
            self.last_grid_2d = (old_solver.width, old_solver.height)
            old_mask_2d = old_solver.get_obstacle_mask().copy()
            if hasattr(old_solver, "get_preset_config"):
                prev_cfg = old_solver.get_preset_config()
                # Never leak Panel2D's centered x=0.44 position into viscous wind-tunnel solvers
                if old_solver.name == "panel_2d":
                    prev_cfg = PresetConfig(
                        preset=prev_cfg.preset,
                        naca_code=prev_cfg.naca_code,
                        aoa_deg=prev_cfg.aoa_deg,
                        size_ratio=prev_cfg.size_ratio,
                        center_x_ratio=0.28,
                        center_y_ratio=0.50,
                    )
                self.last_preset_2d = prev_cfg
        else:
            old_d = int(getattr(old_solver, "depth", old_solver.height))
            self.last_grid_3d = (old_solver.width, old_solver.height, old_d)
            if hasattr(old_solver, "get_preset_3d_config"):
                self.last_preset_3d = old_solver.get_preset_3d_config()
            old_p = old_solver.get_params()
            old_slice_axis = str(old_p.get("slice_axis", "xy"))
            old_slice_pos = float(old_p.get("slice_pos", 0.50))

        target_is_3d = new_name in ("lbm_3d", "stable_3d")
        if target_is_3d:
            nx, ny, nz = self.last_grid_3d
            new_solver = create_solver(new_name, width=nx, height=ny, depth=nz)
            self.solver = new_solver
            if isinstance(new_solver, (Lbm3DSolver, StableFluids3DSolver)):
                if (
                    self.last_preset_3d.preset == "custom_mesh"
                    and self.custom_mesh_bytes is not None
                    and self.custom_mesh_name is not None
                ):
                    self.apply_custom_mesh_to_3d_solver(reset_flow=True)
                else:
                    new_solver.apply_preset_3d(self.last_preset_3d, reset_flow=True)
                    self.sync_display_mesh_to_3d_solver()
                if old_dim == 3:
                    new_solver.set_params(
                        {"slice_axis": old_slice_axis, "slice_pos": old_slice_pos}
                    )
            self.has_custom_brush = False
            self.mesh_version += 1
        else:
            w2, h2 = self.last_grid_2d
            new_solver = create_solver(new_name, width=w2, height=h2)
            self.display_mesh_pos = None
            self.display_mesh_norm = None
            if isinstance(new_solver, (Lbm2DSolver, StableFluids2DSolver, Panel2DSolver)):
                new_solver.apply_preset(self.last_preset_2d, reset_flow=True)
            if (
                old_dim == 2
                and old_mask_2d is not None
                and self.has_custom_brush
                and new_solver.supports_brush
                and old_solver.supports_brush
            ):
                new_solver.set_obstacle(old_mask_2d)

        self.solver = new_solver
        self.substeps = new_solver.default_substeps
        self.history.clear()
        self._last_metrics_step = -1
        self._last_surface_step = -1

        if self.mode == "engineering":
            self.apply_engineering_to_solver(reset_flow=True)
        else:
            self._recompute_units()

        valid_fields = {f.name for f in new_solver.supported_fields}
        if old_field in valid_fields:
            self.active_field = old_field
        else:
            self.active_field = new_solver.supported_fields[0].name

        self.needs_obstacle_sync = True
        self.needs_single_frame = True
        self.needs_telemetry_push = True

    def build_engineering_payload(self) -> dict[str, Any]:
        return {
            "config": asdict(self.eng_config),
            "mapping": self.unit_mapping.to_dict(),
        }

    def build_state_payload(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "active_field": self.active_field,
            "paused": self.paused,
            "target_fps": self.target_fps,
            "substeps": self.substeps,
            "params": self.solver.get_params(),
            "engineering": self.build_engineering_payload(),
            "custom_mesh_name": self.custom_mesh_name,
            "mesh_version": self.mesh_version,
            "surface_mode": self.surface_mode,
            "stream_particles": self.stream_particles_3d,
            "has_custom_brush": self.has_custom_brush,
        }

    def build_hello(self) -> dict[str, Any]:
        return {
            "type": "hello",
            "protocol_version": 1,
            "stage": 6,
            "runtime": {
                "arch": self.runtime.arch,
                "device_label": self.runtime.device_label,
                "is_gpu": self.runtime.is_gpu,
                "taichi_version": self.runtime.taichi_version,
                "python_version": self.runtime.python_version,
                "machine": self.runtime.machine,
            },
            "available_solvers": list_available_solvers(),
            "solver": self.solver.get_info(),
            "state": self.build_state_payload(),
            "history": list(self.history),
        }

    def record_telemetry_snapshot(self) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Collect solver metrics, convert forces to SI, and append to history."""
        metrics = self.solver.get_metrics()
        self.last_metrics = metrics
        mapping = self._recompute_units()

        cd = float(metrics.get("cd", 0.0))
        cl = float(metrics.get("cl", 0.0))
        cs = float(metrics.get("cs", 0.0))
        l_over_d = float(metrics.get("l_over_d", 0.0))
        residual = float(metrics.get("residual", 0.0))

        # Exact SI aerodynamic forces:
        # 2D [N/m]: F = q_dyn * L_ref * C_force; 3D [N]: F = q_dyn * A_ref * C_force
        is_3d = self.solver.dimension == 3
        q_area = (
            mapping.q_dyn_si * max(mapping.ref_area_m2, 1e-12)
            if is_3d
            else mapping.q_dyn_si * self.eng_config.length_si
        )
        fx_si = cd * q_area
        fy_si = cl * q_area
        fz_si = cs * q_area
        t_s = self.solver.step_count * mapping.dt_s

        point: dict[str, Any] | None = None
        should_record = (
            (not self.paused and not self.solver.is_steady)
            or (self.solver.is_steady and len(self.history) == 0)
            or (len(self.history) == 0 and self.solver.step_count > 0)
        )
        if should_record:
            point = {
                "step": self.solver.step_count,
                "t_s": round(t_s, 5),
                "cd": round(cd, 4),
                "cl": round(cl, 4),
                "cs": round(cs, 4),
                "l_over_d": round(l_over_d, 3),
                "fx_si": round(fx_si, 4),
                "fy_si": round(fy_si, 4),
                "fz_si": round(fz_si, 4),
                "residual": residual,
            }
            if not self.history or self.history[-1]["step"] != point["step"]:
                self.history.append(point)
            else:
                self.history[-1] = point

        hist_list = list(self.history)
        window = hist_list[-30:] if hist_list else []
        if window:
            cd_avg = sum(p["cd"] for p in window) / len(window)
            cl_avg = sum(p["cl"] for p in window) / len(window)
            cs_avg = sum(p.get("cs", 0.0) for p in window) / len(window)
            ld_avg = cl_avg / cd_avg if abs(cd_avg) > 1e-3 else 0.0
        else:
            cd_avg, cl_avg, cs_avg, ld_avg = cd, cl, cs, l_over_d

        strouhal = estimate_strouhal(
            hist_list,
            char_length_m=self.eng_config.length_si,
            u_si=self.eng_config.u_si,
        )

        enriched = dict(metrics)
        enriched.update(
            {
                "fx_si": round(fx_si, 4),
                "fy_si": round(fy_si, 4),
                "fz_si": round(fz_si, 4),
                "cd_avg": round(cd_avg, 4),
                "cl_avg": round(cl_avg, 4),
                "cs_avg": round(cs_avg, 4),
                "l_over_d_avg": round(ld_avg, 3),
                "sim_time_s": round(t_s, 4),
                "strouhal": strouhal,
            }
        )
        return enriched, point

    def build_export_report(self) -> dict[str, Any]:
        """Build structured JSON engineering report."""
        hist_list = list(self.history)
        window = hist_list[-40:] if hist_list else []
        cd_avg = sum(p["cd"] for p in window) / len(window) if window else 0.0
        cl_avg = sum(p["cl"] for p in window) / len(window) if window else 0.0
        cs_avg = sum(p.get("cs", 0.0) for p in window) / len(window) if window else 0.0
        fx_avg = sum(p["fx_si"] for p in window) / len(window) if window else 0.0
        fy_avg = sum(p["fy_si"] for p in window) / len(window) if window else 0.0
        fz_avg = sum(p.get("fz_si", 0.0) for p in window) / len(window) if window else 0.0
        strouhal = estimate_strouhal(
            hist_list,
            char_length_m=self.eng_config.length_si,
            u_si=self.eng_config.u_si,
        )
        return {
            "application": "AeroLab",
            "stage": 6,
            "mode": self.mode,
            "runtime": {
                "arch": self.runtime.arch,
                "device_label": self.runtime.device_label,
                "taichi_version": self.runtime.taichi_version,
            },
            "solver": self.solver.get_info(),
            "params": self.solver.get_params(),
            "engineering": self.build_engineering_payload(),
            "summary": {
                "step": self.solver.step_count,
                "samples": len(hist_list),
                "cd_avg": round(cd_avg, 4),
                "cl_avg": round(cl_avg, 4),
                "cs_avg": round(cs_avg, 4),
                "l_over_d_avg": round(cl_avg / cd_avg, 3) if abs(cd_avg) > 1e-3 else 0.0,
                "fx_si_avg_N_per_m": round(fx_avg, 4),
                "fy_si_avg_N_per_m": round(fy_avg, 4),
                "fz_si_avg_N": round(fz_avg, 4),
                "force_units": self.unit_mapping.force_units,
                "strouhal": strouhal,
                "last_residual": hist_list[-1]["residual"] if hist_list else None,
            },
            "history": hist_list,
        }


def create_app(default_solver_name: str = "lbm_2d") -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime = init_taichi()
        app.state.runtime = runtime
        app.state.default_solver = create_solver(default_solver_name, width=384, height=192)
        app.state.gpu_lock = asyncio.Lock()
        app.state.active_session = None
        yield

    app = FastAPI(
        title="AeroLab Simulation Server",
        version="0.6.1",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:8090",
            "http://127.0.0.1:8090",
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
            "stage": 6,
            "runtime": {
                "arch": runtime.arch,
                "device_label": runtime.device_label,
                "is_gpu": runtime.is_gpu,
                "taichi_version": runtime.taichi_version,
                "python_version": runtime.python_version,
                "machine": runtime.machine,
            },
            "available_solvers": list_available_solvers(),
            "fluid_presets": {k: asdict(v) for k, v in FLUID_PRESETS_SI.items()},
            "solver": solver.get_info() if solver else None,
        }

    def _get_gpu_lock() -> asyncio.Lock:
        lock: asyncio.Lock | None = getattr(app.state, "gpu_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            app.state.gpu_lock = lock
        return lock

    def _get_export_session() -> SimulationSession:
        active: SimulationSession | None = getattr(app.state, "active_session", None)
        if active is not None:
            return active
        runtime = getattr(app.state, "runtime", None) or get_runtime_info()
        solver: BaseSolver = getattr(app.state, "default_solver", None) or create_solver(
            default_solver_name, width=384, height=192
        )
        sess = SimulationSession(solver=solver, runtime=runtime, lock=_get_gpu_lock())
        sess.record_telemetry_snapshot()
        return sess

    @app.get("/api/export/json")
    async def export_json() -> Response:
        sess = _get_export_session()
        async with sess.lock:
            report = sess.build_export_report()
        return JSONResponse(
            content=report,
            headers={"Content-Disposition": 'attachment; filename="aerolab_report.json"'},
        )

    @app.get("/api/export/csv")
    async def export_csv() -> Response:
        sess = _get_export_session()
        async with sess.lock:
            report = sess.build_export_report()

        buf = io.StringIO()
        eng = report["engineering"]["config"]
        mp = report["engineering"]["mapping"]
        buf.write(
            f"# AeroLab Report | solver={report['solver']['name']} | mode={report['mode']} "
            f"| U={eng['u_si']} m/s | rho={eng['rho_si']} kg/m^3 | nu={eng['nu_si']} m^2/s "
            f"| L={eng['length_si']} m | Re_target={mp['re_target']} | Re_eff={mp['re_effective']}\n"
        )
        writer = csv.writer(buf)
        is_3d = int(report["solver"].get("dimension", 2)) == 3
        if is_3d:
            writer.writerow(
                [
                    "step",
                    "time_s",
                    "fx_N",
                    "fy_N",
                    "fz_N",
                    "cd",
                    "cl",
                    "cs",
                    "l_over_d",
                    "residual",
                ]
            )
            for pt in report["history"]:
                writer.writerow(
                    [
                        pt["step"],
                        pt["t_s"],
                        pt["fx_si"],
                        pt["fy_si"],
                        pt.get("fz_si", 0.0),
                        pt["cd"],
                        pt["cl"],
                        pt.get("cs", 0.0),
                        pt["l_over_d"],
                        pt["residual"],
                    ]
                )
        else:
            writer.writerow(
                ["step", "time_s", "fx_N_per_m", "fy_N_per_m", "cd", "cl", "l_over_d", "residual"]
            )
            for pt in report["history"]:
                writer.writerow(
                    [
                        pt["step"],
                        pt["t_s"],
                        pt["fx_si"],
                        pt["fy_si"],
                        pt["cd"],
                        pt["cl"],
                        pt["l_over_d"],
                        pt["residual"],
                    ]
                )
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="aerolab_report.csv"'},
        )

    @app.get("/api/3d/particles")
    async def get_3d_particles() -> Response:
        sess = _get_export_session()
        async with sess.lock:
            if not isinstance(sess.solver, (Lbm3DSolver, StableFluids3DSolver)):
                return JSONResponse(
                    status_code=400,
                    content={"error": "Active solver is 2D; switch to a 3D solver first."},
                )
            pts = sess.solver.get_particles()
            grid = [sess.solver.width, sess.solver.height, sess.solver.depth]
        return JSONResponse(
            content={
                "grid": grid,
                "step": sess.solver.step_count,
                "count": int(pts.shape[0]),
                "particles": np.round(pts, 3).tolist(),
            }
        )

    @app.get("/api/3d/streamlines")
    async def get_3d_streamlines(
        rows: int = 6,
        cols: int = 6,
        steps: int = 72,
    ) -> Response:
        sess = _get_export_session()
        async with sess.lock:
            if not isinstance(sess.solver, (Lbm3DSolver, StableFluids3DSolver)):
                return JSONResponse(
                    status_code=400,
                    content={"error": "Active solver is 2D; switch to a 3D solver first."},
                )
            lines = sess.solver.get_streamlines(n_rows=rows, n_cols=cols, max_steps=steps)
            grid = [sess.solver.width, sess.solver.height, sess.solver.depth]
        return JSONResponse(
            content={
                "grid": grid,
                "step": sess.solver.step_count,
                "count": len(lines),
                "streamlines": [np.round(line, 3).tolist() for line in lines],
            }
        )

    @app.get("/api/3d/streamlines-bin")
    async def get_3d_streamlines_bin(
        rows: int = 5,
        cols: int = 5,
        steps: int = 96,
    ) -> Response:
        """Compact little-endian binary 3D streamlines: [u32 nx,ny,nz,n][u32 len_i][f32 x,y,z,spd]."""
        sess = _get_export_session()
        async with sess.lock:
            if not isinstance(sess.solver, (Lbm3DSolver, StableFluids3DSolver)):
                return JSONResponse(
                    status_code=400,
                    content={"error": "Active solver is 2D; switch to a 3D solver first."},
                )
            lines = sess.solver.get_streamlines(n_rows=rows, n_cols=cols, max_steps=steps)
            nx, ny, nz = sess.solver.width, sess.solver.height, sess.solver.depth
            step_num = sess.solver.step_count

        header = struct.pack("<IIII", nx, ny, nz, len(lines))
        lengths = np.array([len(line) for line in lines], dtype="<u4").tobytes()
        chunks = [header, lengths]
        for line in lines:
            if len(line) > 0:
                chunks.append(np.ascontiguousarray(line, dtype="<f4").tobytes())
        return Response(
            content=b"".join(chunks),
            media_type="application/octet-stream",
            headers={
                "X-Grid-Shape": f"{nx},{ny},{nz}",
                "X-Line-Count": str(len(lines)),
                "X-Step": str(step_num),
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/3d/volume")
    async def get_3d_volume(field: str = "speed") -> Response:
        sess = _get_export_session()
        async with sess.lock:
            if not isinstance(sess.solver, (Lbm3DSolver, StableFluids3DSolver)):
                return JSONResponse(
                    status_code=400,
                    content={"error": "Active solver is 2D; switch to a 3D solver first."},
                )
            vol = np.ascontiguousarray(sess.solver.get_volume_f32(field), dtype="<f4")
            nx, ny, nz = vol.shape
        return Response(
            content=vol.tobytes(),
            media_type="application/octet-stream",
            headers={
                "X-Grid-Shape": f"{nx},{ny},{nz}",
                "X-Field-Name": field,
                "Content-Disposition": f'attachment; filename="aerolab_3d_{field}.f32"',
            },
        )

    @app.get("/api/3d/obstacle-mesh")
    async def get_3d_obstacle_mesh(voxel: bool = False) -> Response:
        """Return smooth CAD/STL triangle mesh (or voxel fallback when ``voxel=true``) for Three.js."""
        sess = _get_export_session()
        async with sess.lock:
            if not isinstance(sess.solver, (Lbm3DSolver, StableFluids3DSolver)):
                return JSONResponse(
                    status_code=400,
                    content={"error": "Active solver is 2D; switch to a 3D solver first."},
                )
            nx, ny, nz = sess.solver.width, sess.solver.height, sess.solver.depth
            if voxel:
                vol = sess.solver.get_obstacle_volume()
                positions, normals = extract_obstacle_surface_mesh(vol)
            else:
                if sess.display_mesh_pos is None or sess.display_mesh_norm is None:
                    sess.sync_display_mesh_to_3d_solver()
                positions = (
                    sess.display_mesh_pos
                    if sess.display_mesh_pos is not None
                    else np.zeros((0, 3), dtype="<f4")
                )
                normals = (
                    sess.display_mesh_norm
                    if sess.display_mesh_norm is not None
                    else np.zeros((0, 3), dtype="<f4")
                )
            n_verts = int(positions.shape[0])
            payload = struct.pack("<I", n_verts) + positions.tobytes() + normals.tobytes()
            mesh_ver = sess.mesh_version
        return Response(
            content=payload,
            media_type="application/octet-stream",
            headers={
                "X-Grid-Shape": f"{nx},{ny},{nz}",
                "X-Vertex-Count": str(n_verts),
                "X-Mesh-Version": str(mesh_ver),
                "X-Mesh-Mode": "voxel" if voxel else "smooth",
                "Cache-Control": "no-store",
            },
        )

    @app.post("/api/3d/upload-mesh")
    async def upload_3d_mesh(file: UploadFile = File(...)) -> Response:
        """Upload and voxelize an .stl / .obj 3D geometry into the active 3D solver."""
        filename = file.filename or "model.stl"
        raw = await file.read()
        if len(raw) == 0:
            return JSONResponse(status_code=400, content={"error": "Uploaded file is empty."})
        if len(raw) > 50 * 1024 * 1024:
            return JSONResponse(
                status_code=413, content={"error": "File exceeds 50 MB limit."}
            )

        sess = _get_export_session()
        async with sess.lock:
            if not isinstance(sess.solver, (Lbm3DSolver, StableFluids3DSolver)):
                sess.switch_solver("lbm_3d")
                app.state.default_solver = sess.solver
            sess.custom_mesh_bytes = raw
            sess.custom_mesh_name = filename
            try:
                summary = sess.apply_custom_mesh_to_3d_solver(reset_flow=True)
            except Exception as exc:
                return JSONResponse(status_code=400, content={"error": str(exc)})
            state_payload = sess.build_state_payload()
        return JSONResponse(
            content={
                "status": "ok",
                "mesh": summary,
                "state": state_payload,
            }
        )

    @app.get("/api/export/vti")
    async def export_vtk_vti() -> Response:
        """Export full 3D volume (speed, pressure, q_criterion, obstacle) as VTK .vti."""
        sess = _get_export_session()
        async with sess.lock:
            if not isinstance(sess.solver, (Lbm3DSolver, StableFluids3DSolver)):
                return JSONResponse(
                    status_code=400,
                    content={"error": "VTK .vti export requires an active 3D solver."},
                )
            mp = sess.unit_mapping
            is_eng = sess.mode == "engineering"
            speed = sess.solver.get_volume_f32("speed")
            pressure = sess.solver.get_volume_f32("pressure")
            q_crit = sess.solver.get_volume_f32("q_criterion")
            if is_eng:
                speed = speed * np.float32(mp.vel_scale)
                pressure = pressure * np.float32(mp.pressure_scale)
                q_crit = q_crit * np.float32(mp.vorticity_scale**2)
            obs = sess.solver.get_obstacle_volume()
            vti_bytes = build_vtk_image_data_vti(
                sess.solver.width,
                sess.solver.height,
                sess.solver.depth,
                spacing=mp.dx_m if is_eng else 1.0,
                fields={
                    "speed": speed,
                    "pressure": pressure,
                    "q_criterion": q_crit,
                },
                obstacle=obs,
            )
            step = sess.solver.step_count
        return Response(
            content=vti_bytes,
            media_type="application/xml",
            headers={
                "Content-Disposition": f'attachment; filename="aerolab_3d_step{step}.vti"',
            },
        )

    @app.websocket("/ws/sim")
    async def simulation_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        runtime = getattr(app.state, "runtime", None) or get_runtime_info()
        solver: BaseSolver = getattr(app.state, "default_solver", None) or create_solver(
            default_solver_name, width=384, height=192
        )
        session = SimulationSession(solver=solver, runtime=runtime, lock=_get_gpu_lock())
        app.state.active_session = session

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
            total_bytes = len(payload)

            if isinstance(session.solver, (Lbm3DSolver, StableFluids3DSolver)):
                if session.stream_particles_3d:
                    pts = session.solver.get_particles()
                    session.seq += 1
                    p_frame = encode_particles_f32(
                        pts,
                        step=session.solver.step_count,
                        compute_ms=compute_ms,
                        seq=session.seq,
                    )
                    await websocket.send_bytes(p_frame)
                    total_bytes += len(p_frame)

                if session.surface_mode != "solid" and (
                    session.solver.step_count != session._last_surface_step
                    or session.surface_mode != session._last_surface_mode
                ):
                    surf = session.solver.get_surface_scalar_u8(session.surface_mode)
                    if surf is not None:
                        data_u8, s_min, s_max = surf
                        mode_id = 1 if session.surface_mode == "speed" else 0
                        session.seq += 1
                        s_frame = encode_surface_u8(
                            data_u8,
                            step=session.solver.step_count,
                            mode_id=mode_id,
                            min_val=s_min,
                            max_val=s_max,
                            compute_ms=compute_ms,
                            seq=session.seq,
                        )
                        await websocket.send_bytes(s_frame)
                        total_bytes += len(s_frame)
                        session._last_surface_step = session.solver.step_count
                        session._last_surface_mode = session.surface_mode
            return total_bytes, encode_ms

        async def send_telemetry_now(
            server_fps: float,
            compute_ms: float,
            encode_ms: float,
            frame_bytes: int,
        ) -> None:
            enriched, point = session.record_telemetry_snapshot()
            session._last_metrics_step = session.solver.step_count
            await websocket.send_json(
                {
                    "type": "telemetry",
                    "step": session.solver.step_count,
                    "grid": (
                        [
                            session.solver.width,
                            session.solver.height,
                            int(getattr(session.solver, "depth", session.solver.height)),
                        ]
                        if session.solver.dimension == 3
                        else [session.solver.width, session.solver.height]
                    ),
                    "mode": session.mode,
                    "paused": session.paused,
                    "active_field": session.active_field,
                    "server_fps": round(server_fps, 1),
                    "compute_ms": round(compute_ms, 3),
                    "encode_ms": round(encode_ms, 3),
                    "frame_bytes": frame_bytes,
                    "metrics": enriched,
                    "engineering": session.build_engineering_payload(),
                    "history_point": point,
                    "mesh_version": session.mesh_version,
                    "custom_mesh_name": session.custom_mesh_name,
                    "surface_mode": session.surface_mode,
                }
            )
            session.needs_telemetry_push = False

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
                        mp = session.unit_mapping
                        if session.mode == "engineering":
                            sample["speed_si"] = round(float(sample.get("speed", 0.0)) * mp.vel_scale, 3)
                            if "ux" in sample and "uy" in sample:
                                sample["ux_si"] = round(float(sample["ux"]) * mp.vel_scale, 3)
                                sample["uy_si"] = round(float(sample["uy"]) * mp.vel_scale, 3)
                                if "uz" in sample:
                                    sample["uz_si"] = round(float(sample["uz"]) * mp.vel_scale, 3)
                            sample["pressure_si"] = round(
                                float(sample.get("pressure", 0.0)) * mp.pressure_scale, 2
                            )
                            sample["vorticity_si"] = round(
                                float(sample.get("vorticity", 0.0)) * mp.vorticity_scale, 2
                            )
                    await websocket.send_json({"type": "probe_result", "data": sample})
                    continue

                async with session.lock:
                    if msg_type == "set_mode":
                        session.set_mode(str(msg.get("mode", "sandbox")))
                        await websocket.send_json(session.build_hello())

                    elif msg_type == "set_engineering":
                        cfg_raw = msg.get("config") or {}
                        apply_bench = bool(msg.get("apply_benchmark", False))
                        session.set_engineering(cfg_raw, apply_benchmark=apply_bench)
                        app.state.default_solver = session.solver
                        await websocket.send_json(session.build_hello())
                        await send_obstacle_if_needed()

                    elif msg_type == "clear_history":
                        session.clear_history()
                        await websocket.send_json({"type": "history_cleared"})

                    elif msg_type == "set_solver":
                        target = str(msg.get("solver", "lbm_2d"))
                        session.switch_solver(target)
                        app.state.default_solver = session.solver
                        await websocket.send_json(session.build_hello())
                        await send_obstacle_if_needed()

                    elif msg_type == "set_params":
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
                        if "stream_particles" in params:
                            session.stream_particles_3d = bool(params["stream_particles"])
                        if "surface_mode" in params:
                            sm = str(params["surface_mode"])
                            if sm in ("cp", "speed", "solid"):
                                session.surface_mode = sm
                                session._last_surface_step = -1
                                session.needs_single_frame = True
                        old_params = session.solver.get_params()
                        old_radius = old_params.get("radius_ratio")
                        old_slice = (old_params.get("slice_axis"), old_params.get("slice_index"))
                        updated = session.solver.set_params(params)
                        new_slice = (updated.get("slice_axis"), updated.get("slice_index"))
                        if updated.get("radius_ratio") != old_radius or new_slice != old_slice:
                            session.needs_obstacle_sync = True
                            if session.paused and updated.get("radius_ratio") != old_radius:
                                session.solver.step(substeps=1)
                        session._recompute_units()
                        session.needs_single_frame = True
                        session.needs_telemetry_push = True
                        await websocket.send_json(
                            {
                                "type": "state_ack",
                                "state": session.build_state_payload(),
                            }
                        )

                    elif msg_type == "brush":
                        if isinstance(session.solver, (Lbm2DSolver, StableFluids2DSolver)):
                            session.solver.paint_stroke(
                                x0=float(msg.get("x0", 0.0)),
                                y0=float(msg.get("y0", 0.0)),
                                x1=float(msg.get("x1", 0.0)),
                                y1=float(msg.get("y1", 0.0)),
                                radius=float(msg.get("radius", 6.0)),
                                erase=bool(msg.get("erase", False)),
                            )
                            session.has_custom_brush = True
                            session.needs_obstacle_sync = True
                            session.needs_single_frame = True

                    elif msg_type == "set_preset":
                        if isinstance(
                            session.solver,
                            (Lbm2DSolver, StableFluids2DSolver, Panel2DSolver),
                        ):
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
                            session.has_custom_brush = False
                            session.history.clear()
                            if session.mode == "engineering":
                                session.apply_engineering_to_solver(reset_flow=False)
                            else:
                                session._recompute_units()
                            session.needs_obstacle_sync = True
                            session.needs_single_frame = True
                            session.needs_telemetry_push = True
                            await websocket.send_json(
                                {
                                    "type": "state_ack",
                                    "state": session.build_state_payload(),
                                    "history_cleared": True,
                                }
                            )
                            await send_obstacle_if_needed()

                    elif msg_type == "set_preset_3d":
                        if isinstance(session.solver, (Lbm3DSolver, StableFluids3DSolver)):
                            cur = session.solver.get_params()
                            raw_code = str(msg.get("naca_code", cur.get("naca_code", "2412")))
                            _, _, _, clean_code = parse_naca4_code(raw_code)
                            target_preset = str(
                                msg.get("preset_3d", cur.get("preset_3d", "sphere"))
                            )
                            cfg3 = Preset3DConfig(
                                preset=target_preset,
                                naca_code=clean_code,
                                pitch_deg=float(msg.get("pitch_deg", cur.get("pitch_deg", 8.0))),
                                yaw_deg=float(msg.get("yaw_deg", cur.get("yaw_deg", 0.0))),
                                roll_deg=float(msg.get("roll_deg", cur.get("roll_deg", 0.0))),
                                size_ratio=float(msg.get("size_ratio", cur.get("size_ratio", 0.30))),
                                span_ratio=float(msg.get("span_ratio", cur.get("span_ratio", 0.62))),
                            )
                            reset_flow = bool(msg.get("reset_flow", True))
                            session.last_preset_3d = cfg3
                            if (
                                target_preset == "custom_mesh"
                                and session.custom_mesh_bytes is not None
                            ):
                                session.apply_custom_mesh_to_3d_solver(reset_flow=reset_flow)
                            else:
                                session.solver.apply_preset_3d(cfg3, reset_flow=reset_flow)
                                session.sync_display_mesh_to_3d_solver()
                                session.history.clear()
                                session.mesh_version += 1
                                if session.mode == "engineering":
                                    session.apply_engineering_to_solver(reset_flow=False)
                                else:
                                    session._recompute_units()
                                session.needs_obstacle_sync = True
                                session.needs_single_frame = True
                                session.needs_telemetry_push = True
                            await websocket.send_json(
                                {
                                    "type": "state_ack",
                                    "state": session.build_state_payload(),
                                    "history_cleared": True,
                                }
                            )
                            await send_obstacle_if_needed()

                    elif msg_type == "clear_obstacles":
                        if isinstance(session.solver, (Lbm2DSolver, StableFluids2DSolver)):
                            session.solver.clear_obstacles()
                            session.has_custom_brush = False
                            session.history.clear()
                            session.needs_obstacle_sync = True
                            session.needs_single_frame = True
                            session.needs_telemetry_push = True
                            await websocket.send_json(
                                {
                                    "type": "state_ack",
                                    "state": session.build_state_payload(),
                                    "history_cleared": True,
                                }
                            )
                            await send_obstacle_if_needed()

                    elif msg_type == "resize":
                        width = int(msg.get("width", session.solver.width))
                        height = int(msg.get("height", session.solver.height))
                        if isinstance(session.solver, (Lbm3DSolver, StableFluids3DSolver)):
                            depth = int(msg.get("depth", height))
                            session.solver.resize(width, height, depth)
                            session.last_grid_3d = (
                                session.solver.width,
                                session.solver.height,
                                session.solver.depth,
                            )
                            if (
                                session.last_preset_3d.preset == "custom_mesh"
                                and session.custom_mesh_bytes is not None
                            ):
                                session.apply_custom_mesh_to_3d_solver(reset_flow=True)
                            else:
                                session.sync_display_mesh_to_3d_solver()
                                session.mesh_version += 1
                        else:
                            session.solver.resize(width, height)
                            session.last_grid_2d = (session.solver.width, session.solver.height)
                        session.has_custom_brush = False
                        session.history.clear()
                        if session.mode == "engineering":
                            session.apply_engineering_to_solver(reset_flow=True)
                        else:
                            session._recompute_units()
                        session.needs_obstacle_sync = True
                        session.needs_single_frame = True
                        session.needs_telemetry_push = True
                        await websocket.send_json(session.build_hello())
                        await send_obstacle_if_needed()

                    elif msg_type == "reset":
                        session.solver.reset()
                        session.history.clear()
                        session._last_metrics_step = -1
                        session._last_surface_step = -1
                        session.needs_obstacle_sync = True
                        session.needs_single_frame = True
                        session.needs_telemetry_push = True
                        await websocket.send_json({"type": "history_cleared"})

                    elif msg_type == "step_once":
                        session.paused = True
                        compute_ms = session.solver.step(substeps=session.substeps)
                        await send_obstacle_if_needed()
                        n_bytes, enc_ms = await send_current_field(compute_ms)
                        await send_telemetry_now(0.0, compute_ms, enc_ms, n_bytes)

        async def streamer_loop() -> None:
            last_telemetry_ts = time.perf_counter()
            frames_in_window = 0
            compute_ms_acc = 0.0
            encode_ms_acc = 0.0
            last_frame_bytes = 0
            last_compute_ms = 0.0
            last_encode_ms = 0.0

            while True:
                loop_start = time.perf_counter()
                did_send = False
                compute_ms = 0.0
                encode_ms = 0.0
                is_steady = False

                async with session.lock:
                    is_steady = session.solver.is_steady
                    if session.needs_obstacle_sync:
                        await send_obstacle_if_needed()

                    if is_steady:
                        if session.needs_single_frame:
                            compute_ms = session.solver.step(substeps=1)
                            last_frame_bytes, encode_ms = await send_current_field(compute_ms)
                            last_compute_ms = compute_ms
                            last_encode_ms = encode_ms
                            session.needs_single_frame = False
                            session.needs_telemetry_push = True
                            did_send = True
                    elif not session.paused:
                        compute_ms = session.solver.step(substeps=session.substeps)
                        last_frame_bytes, encode_ms = await send_current_field(compute_ms)
                        last_compute_ms = compute_ms
                        last_encode_ms = encode_ms
                        session.needs_single_frame = False
                        did_send = True
                    elif session.needs_single_frame:
                        last_frame_bytes, encode_ms = await send_current_field(0.0)
                        last_encode_ms = encode_ms
                        session.needs_single_frame = False
                        did_send = True

                    if session.needs_telemetry_push:
                        await send_telemetry_now(
                            0.0 if (is_steady or session.paused) else float(session.target_fps),
                            last_compute_ms,
                            last_encode_ms,
                            last_frame_bytes,
                        )
                        last_telemetry_ts = time.perf_counter()

                if did_send:
                    frames_in_window += 1
                    compute_ms_acc += compute_ms
                    encode_ms_acc += encode_ms

                now = time.perf_counter()
                elapsed_tel = now - last_telemetry_ts
                if elapsed_tel >= 0.25:
                    denom = max(frames_in_window, 1)
                    server_fps = (
                        frames_in_window / elapsed_tel
                        if (not session.paused and not is_steady)
                        else 0.0
                    )
                    avg_compute = (
                        last_compute_ms if is_steady else (compute_ms_acc / denom)
                    )
                    avg_encode = last_encode_ms if is_steady else (encode_ms_acc / denom)
                    async with session.lock:
                        should_push = (
                            not (session.paused or is_steady)
                            or session.solver.step_count != session._last_metrics_step
                            or session.needs_telemetry_push
                        )
                        if should_push:
                            await send_telemetry_now(
                                server_fps, avg_compute, avg_encode, last_frame_bytes
                            )
                    last_telemetry_ts = now
                    frames_in_window = 0
                    compute_ms_acc = 0.0
                    encode_ms_acc = 0.0

                frame_budget = 1.0 / max(session.target_fps, 10)
                if session.paused or is_steady:
                    await asyncio.sleep(0.025)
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
            if getattr(app.state, "active_session", None) is session:
                app.state.active_session = None
            for task in (recv_task, stream_task):
                if not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task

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
