"""Stage 2 tests: 2D geometry (NACA, brush), 2D LBM D2Q9 physics & stability, and WS controls."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.geometry.shapes_2d import (
    PresetConfig,
    apply_brush_stroke,
    build_preset_mask,
    generate_naca4_polygon,
)
from app.main import create_app
from app.protocol import FRAME_TYPE_FIELD_U8, FRAME_TYPE_OBSTACLE_U8, decode_frame
from app.solvers import Lbm2DSolver


def test_naca4_symmetry_and_aoa_rotation() -> None:
    # Symmetric NACA 0012 at 0 deg should have symmetric upper/lower bounds around center_y
    poly0 = generate_naca4_polygon("0012", chord=100.0, center_x=100.0, center_y=80.0, aoa_deg=0.0)
    assert np.isclose(poly0[:, 1].mean(), 80.0, atol=0.2)

    # Positive AoA pitches leading edge UP (+y) and trailing edge DOWN (-y)
    poly15 = generate_naca4_polygon("0012", chord=100.0, center_x=100.0, center_y=80.0, aoa_deg=15.0)
    le_idx = int(np.argmin(poly15[:, 0]))
    te_idx = int(np.argmax(poly15[:, 0]))
    assert poly15[le_idx, 1] > poly15[te_idx, 1], "Positive AoA must raise leading edge above trailing edge"


def test_presets_and_brush_stroke_margins() -> None:
    for preset in ("cylinder", "naca", "square", "wedge"):
        mask, char_len = build_preset_mask(256, 128, PresetConfig(preset=preset, aoa_deg=10.0))
        assert mask.shape == (128, 256)
        assert int(mask.sum()) > 50, f"Preset {preset} produced too few solid cells"
        assert char_len > 10.0
        # Inlet / outlet / wall margins must stay fluid
        assert int(mask[:, :4].sum()) == 0
        assert int(mask[:, -4:].sum()) == 0

    empty_mask, _ = build_preset_mask(256, 128, PresetConfig(preset="empty"))
    assert int(empty_mask.sum()) == 0

    # Paint a diagonal stroke and erase part of it
    apply_brush_stroke(empty_mask, x0=40, y0=40, x1=100, y1=80, radius=6.0, erase=False)
    painted = int(empty_mask.sum())
    assert painted > 300
    apply_brush_stroke(empty_mask, x0=60, y0=50, x1=80, y1=70, radius=6.0, erase=True)
    assert int(empty_mask.sum()) < painted


def test_lbm_2d_karman_wake_smoke_and_brush_stability() -> None:
    solver = Lbm2DSolver(width=192, height=96)
    solver.set_params({"u_inlet": 0.085, "viscosity": 0.016})

    # Advance 450 LBM steps to develop stagnation, separation, and wake vortices
    compute_ms = solver.step(substeps=40)
    assert compute_ms >= 0.0
    for _ in range(10):
        solver.step(substeps=40)

    speed_field = solver.get_field("speed", as_float32=True)
    vort_field = solver.get_field("vorticity", as_float32=True)
    press_field = solver.get_field("pressure", as_float32=True)
    smoke_field = solver.get_field("smoke", as_float32=True)

    for fd in (speed_field, vort_field, press_field, smoke_field):
        assert fd.data_f32 is not None
        assert fd.data_f32.shape == (96, 192)
        assert np.all(np.isfinite(fd.data_f32)), f"Non-finite values found in {fd.field_name}"

    # Verify physically sensible wake & shear vorticity (both positive & negative curl present)
    vort = vort_field.data_f32
    assert float(vort.max()) > 0.005
    assert float(vort.min()) < -0.005

    # Verify smoke has advected far downstream from inlet
    smoke = smoke_field.data_f32
    assert float(smoke[:, 30:80].max()) > 0.15

    # Live brush edit (paint + erase) must remain completely finite and stable
    solver.paint_stroke(x0=110, y0=30, x1=110, y1=65, radius=5.0, erase=False)
    solver.step(substeps=30)
    solver.paint_stroke(x0=110, y0=35, x1=110, y1=60, radius=6.0, erase=True)
    solver.step(substeps=30)

    metrics = solver.get_metrics()
    assert 0.01 < metrics["max_speed"] <= 0.29
    assert metrics["reynolds"] > 30.0
    assert 0.51 < metrics["tau"] < 1.0

    # Switch to stalled NACA 2412 airfoil live without NaN blowup
    solver.apply_preset(PresetConfig(preset="naca", naca_code="2412", aoa_deg=16.0, size_ratio=0.28))
    solver.step(substeps=40)
    assert np.all(np.isfinite(solver.get_field("vorticity", as_float32=True).data_f32))


def test_ws_lbm_presets_and_brush_commands() -> None:
    app = create_app(default_solver_name="lbm_2d")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/sim") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            assert hello["solver"]["name"] == "lbm_2d"
            assert len(hello["solver"]["fields"]) == 4

            ws.send_json({"type": "set_params", "params": {"paused": True}})
            ws.send_json(
                {
                    "type": "set_preset",
                    "preset": "naca",
                    "naca_code": "2412",
                    "aoa_deg": 12.0,
                    "size_ratio": 0.26,
                }
            )
            ws.send_json(
                {
                    "type": "brush",
                    "x0": 200,
                    "y0": 90,
                    "x1": 215,
                    "y1": 90,
                    "radius": 6,
                    "erase": False,
                }
            )

            got_naca_ack = False
            got_mask = False
            got_field = False
            for _ in range(20):
                msg = ws.receive()
                if "bytes" in msg and msg["bytes"] is not None:
                    frame = decode_frame(msg["bytes"])
                    if frame.frame_type == FRAME_TYPE_OBSTACLE_U8:
                        got_mask = True
                    elif frame.frame_type == FRAME_TYPE_FIELD_U8:
                        got_field = True
                elif "text" in msg and msg["text"] is not None:
                    if '"naca"' in msg["text"] and '"2412"' in msg["text"]:
                        got_naca_ack = True
                if got_naca_ack and got_mask and got_field:
                    break

            assert got_naca_ack, "Expected state_ack confirming NACA 2412 preset"
            assert got_mask, "Expected updated obstacle mask binary frame"
            assert got_field, "Expected LBM scalar field binary frame"
