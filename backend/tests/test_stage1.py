"""Stage 1 verification tests: protocol, Taichi solver, REST & Binary WebSocket."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app
from app.protocol import (
    FRAME_TYPE_FIELD_U8,
    FRAME_TYPE_OBSTACLE_U8,
    HEADER_SIZE,
    decode_frame,
    encode_field_u8,
    encode_obstacle_u8,
)
from app.solvers import DemoGpuSolver


def test_binary_protocol_roundtrip() -> None:
    arr = np.arange(32 * 16, dtype=np.uint8).reshape((16, 32))
    raw = encode_field_u8(
        arr,
        step=42,
        field_id=1,
        min_val=-5.5,
        max_val=5.5,
        compute_ms=0.75,
        seq=7,
    )
    assert len(raw) == HEADER_SIZE + 32 * 16

    decoded = decode_frame(raw)
    assert decoded.frame_type == FRAME_TYPE_FIELD_U8
    assert decoded.width == 32
    assert decoded.height == 16
    assert decoded.step == 42
    assert decoded.field_id == 1
    assert np.isclose(decoded.min_val, -5.5)
    assert np.isclose(decoded.max_val, 5.5)
    assert np.isclose(decoded.compute_ms, 0.75)
    assert decoded.seq == 7
    assert np.array_equal(decoded.payload, arr)


def test_obstacle_mask_protocol_roundtrip() -> None:
    mask = np.zeros((12, 24), dtype=np.uint8)
    mask[4:8, 6:10] = 1
    raw = encode_obstacle_u8(mask, step=1, seq=2)
    decoded = decode_frame(raw)
    assert decoded.frame_type == FRAME_TYPE_OBSTACLE_U8
    assert np.array_equal(decoded.payload, mask)


def test_demo_gpu_solver_fields_and_resize() -> None:
    solver = DemoGpuSolver(width=128, height=64)
    compute_ms = solver.step(substeps=2)
    assert compute_ms >= 0.0
    assert solver.step_count >= 3

    for field_name in ("speed", "vorticity", "pressure"):
        field = solver.get_field(field_name)
        assert field.data_u8 is not None
        assert field.data_u8.shape == (64, 128)
        assert field.data_u8.dtype == np.uint8
        assert int(field.data_u8.max()) > int(field.data_u8.min())

    mask = solver.get_obstacle_mask()
    assert mask.shape == (64, 128)
    assert int(mask.sum()) > 10

    probe = solver.probe(64, 32)
    assert "speed" in probe and "vorticity" in probe and "pressure" in probe

    solver.resize(192, 96)
    assert solver.width == 192 and solver.height == 96
    assert solver.get_field("speed").data_u8.shape == (96, 192)


def test_api_health_and_ws_stream() -> None:
    app = create_app(default_solver_name="demo_gpu")
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["stage"] >= 1
        assert body["runtime"]["arch"] in ("metal", "cpu", "cuda", "vulkan", "arm64", "x64")

        with client.websocket_connect("/ws/sim") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            assert hello["solver"]["name"] == "demo_gpu"

            # Pause immediately so message order is deterministic
            ws.send_json({"type": "set_params", "params": {"paused": True}})

            got_obstacle = False
            got_field = False
            got_pong = False
            ws.send_json({"type": "ping", "client_ts": 12345.0})

            for _ in range(12):
                msg = ws.receive()
                if "bytes" in msg and msg["bytes"] is not None:
                    frame = decode_frame(msg["bytes"])
                    if frame.frame_type == FRAME_TYPE_OBSTACLE_U8:
                        got_obstacle = True
                    elif frame.frame_type == FRAME_TYPE_FIELD_U8:
                        got_field = True
                        assert frame.width == 384 and frame.height == 192
                elif "text" in msg and msg["text"] is not None:
                    data = msg["text"]
                    if '"pong"' in data:
                        got_pong = True
                if got_obstacle and got_field and got_pong:
                    break

            assert got_obstacle, "Expected initial obstacle mask binary frame"
            assert got_field, "Expected initial scalar field binary frame"
            assert got_pong, "Expected ping/pong latency response"
