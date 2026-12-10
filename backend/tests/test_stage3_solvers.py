"""Stage 3 tests: Smagorinsky LES, Stable Fluids 2D, Vortex Panel Method, and live WS switching."""

from __future__ import annotations

import math

import numpy as np
from fastapi.testclient import TestClient

from app.geometry.shapes_2d import PresetConfig
from app.main import create_app
from app.protocol import FRAME_TYPE_FIELD_U8, decode_frame
from app.solvers import LbmLes2DSolver, Panel2DSolver, StableFluids2DSolver


def test_lbm_les_high_re_stability_and_eddy_viscosity() -> None:
    solver = LbmLes2DSolver(width=192, height=96)
    # Aggressive low molecular viscosity (Re > 1500) where plain BGK would diverge
    solver.set_params({"u_inlet": 0.095, "viscosity": 0.0012, "smagorinsky_cs": 0.18})

    for _ in range(8):
        solver.step(substeps=30)

    metrics = solver.get_metrics()
    assert metrics["reynolds"] > 1000.0
    assert metrics["max_nu_t"] > 0.0, "Smagorinsky LES must generate non-zero subgrid eddy viscosity"
    assert 0.02 < metrics["max_speed"] <= 0.29

    vort = solver.get_field("vorticity", as_float32=True).data_f32
    assert vort is not None and np.all(np.isfinite(vort))
    assert float(vort.max()) > 0.005 and float(vort.min()) < -0.005


def test_stable_fluids_2d_unconditional_stability_and_brush() -> None:
    solver = StableFluids2DSolver(width=192, height=96)
    # High velocity + strong vorticity confinement + aggressive live brush edits
    solver.set_params({"u_inlet": 2.4, "viscosity": 0.01, "vorticity_eps": 0.45})

    for _ in range(15):
        solver.step(substeps=2)

    solver.paint_stroke(x0=100, y0=25, x1=100, y1=70, radius=6.0, erase=False)
    solver.step(substeps=4)
    solver.paint_stroke(x0=100, y0=40, x1=100, y1=55, radius=6.0, erase=True)
    solver.step(substeps=4)

    for fname in ("speed", "vorticity", "pressure", "smoke"):
        fd = solver.get_field(fname, as_float32=True)
        assert fd.data_f32 is not None
        assert np.all(np.isfinite(fd.data_f32)), f"Non-finite values in Stable Fluids {fname}"

    metrics = solver.get_metrics()
    assert 0.5 < metrics["max_speed"] < 15.0
    smoke = solver.get_field("smoke", as_float32=True).data_f32
    assert float(smoke[:, 35:90].max()) > 0.15


def test_panel_2d_naca0012_and_naca2412_aerodynamic_accuracy() -> None:
    solver = Panel2DSolver(width=256, height=128)

    # 1. Symmetric NACA 0012 at 0 deg -> Cl == 0, Cm_c4 == 0
    solver.apply_preset(PresetConfig(preset="naca", naca_code="0012", aoa_deg=0.0, size_ratio=0.32))
    m0 = solver.get_metrics()
    assert abs(m0["cl"]) < 0.02, f"Expected ~0 lift for symmetric NACA 0012 at 0 deg, got {m0['cl']}"
    assert abs(m0["cm_c4"]) < 0.02

    # 2. NACA 0012 at +5 deg -> thin airfoil theory 2*pi*sin(5°) ≈ 0.548 (with 12% thickness ~0.59-0.62)
    solver.apply_preset(PresetConfig(preset="naca", naca_code="0012", aoa_deg=5.0, size_ratio=0.32))
    m5 = solver.get_metrics()
    expected_thin_5 = 2.0 * math.pi * math.sin(math.radians(5.0))
    assert expected_thin_5 * 0.90 < m5["cl"] < expected_thin_5 * 1.22, f"Unexpected Cl(5°): {m5['cl']}"
    assert abs(m5["cl"] - m5["cl_pressure"]) < 0.06, "Kutta-Joukowski Cl and pressure-integrated Cl must agree"

    # 3. Linearity: Cl(10°) ≈ 2 * Cl(5°)
    solver.apply_preset(PresetConfig(preset="naca", naca_code="0012", aoa_deg=10.0, size_ratio=0.32))
    m10 = solver.get_metrics()
    assert 1.85 < (m10["cl"] / m5["cl"]) < 2.15

    # 4. Cambered NACA 2412 at 0 deg -> positive lift (~0.24) and nose-down pitching moment (Cm_c4 < -0.02)
    solver.apply_preset(PresetConfig(preset="naca", naca_code="2412", aoa_deg=0.0, size_ratio=0.32))
    m_cam = solver.get_metrics()
    assert 0.16 < m_cam["cl"] < 0.34, f"Expected NACA 2412 zero-AoA Cl ~0.25, got {m_cam['cl']}"
    assert m_cam["cm_c4"] < -0.02, f"Expected nose-down Cm_c4 < -0.02 for NACA 2412, got {m_cam['cm_c4']}"
    assert len(m_cam["cp_upper"]) >= 12 and len(m_cam["cp_lower"]) >= 12

    # 5. Cylinder potential flow -> Cl ≈ 0, Cp_max ≈ +1, Cp_min ≈ -3
    solver.apply_preset(PresetConfig(preset="cylinder", size_ratio=0.26))
    m_cyl = solver.get_metrics()
    assert abs(m_cyl["cl"]) < 0.02
    assert 0.85 < m_cyl["cp_max"] < 1.05
    assert -3.2 < m_cyl["cp_min"] < -2.7

    # 6. Verify all 3 rendered fields are finite and non-trivial
    for fname in ("streamlines", "pressure", "speed"):
        fd = solver.get_field(fname, as_float32=True)
        assert fd.data_f32 is not None and np.all(np.isfinite(fd.data_f32))
        assert float(fd.data_f32.max()) > float(fd.data_f32.min())


def test_ws_live_solver_switching_preserves_airfoil() -> None:
    app = create_app(default_solver_name="lbm_2d")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/sim") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            solvers_2d = [s for s in hello["available_solvers"] if s["dimension"] == 2]
            assert len(solvers_2d) == 4

            # Set NACA 2412 at 8 deg, pause, then cycle through all 3 other solvers
            ws.send_json({"type": "set_params", "params": {"paused": True}})
            ws.send_json(
                {
                    "type": "set_preset",
                    "preset": "naca",
                    "naca_code": "2412",
                    "aoa_deg": 8.0,
                    "size_ratio": 0.28,
                }
            )

            for target_solver in ("lbm_les_2d", "stable_2d", "panel_2d"):
                ws.send_json({"type": "set_solver", "solver": target_solver})
                got_hello = False
                got_field = False
                for _ in range(20):
                    msg = ws.receive()
                    if "text" in msg and msg["text"] is not None:
                        if f'"name":"{target_solver}"' in msg["text"].replace(" ", ""):
                            got_hello = True
                            assert '"naca"' in msg["text"]
                            assert '"2412"' in msg["text"]
                    elif "bytes" in msg and msg["bytes"] is not None:
                        frame = decode_frame(msg["bytes"])
                        if frame.frame_type == FRAME_TYPE_FIELD_U8:
                            got_field = True
                    if got_hello and got_field:
                        break
                assert got_hello, f"Failed to receive hello handshake for {target_solver}"
                assert got_field, f"Failed to receive binary field frame for {target_solver}"
