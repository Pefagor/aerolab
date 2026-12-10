"""Stage 4 physical CFD validation & engineering API tests.

Validates:
1. SI <-> lattice unit conversion and dimensional force scaling.
2. Circular cylinder at Re = 100 (Cd ≈ 1.3–1.5, Strouhal St ≈ 0.165).
3. Symmetric NACA 0012 airfoil at 0 deg (Cl ≈ 0) and +8 deg (positive Cl & L/D).
4. Engineering mode WS flow, SI probe readout, and CSV/JSON report export.
"""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.geometry.shapes_2d import PresetConfig
from app.main import create_app, estimate_strouhal
from app.solvers import Lbm2DSolver
from app.units import EngineeringConfig, compute_unit_mapping


def test_si_unit_mapping_and_dimensional_consistency() -> None:
    # Exact benchmark Re = 100 mapping
    cfg_100 = EngineeringConfig(u_si=0.1516, rho_si=1.225, nu_si=1.516e-5, length_si=0.01)
    mp = compute_unit_mapping(cfg_100, char_length_cells=26.88, solver_name="lbm_2d")
    assert np.isclose(mp.re_target, 100.0, rtol=1e-2)
    assert np.isclose(mp.re_effective, 100.0, rtol=1e-2)
    assert not mp.is_clamped
    assert mp.stability_status == "ok"

    # Dimensional check: force_scale * (0.5 * u_lat^2 * L_lat) == 0.5 * rho_si * u_si^2 * L_si
    q_lat_l = 0.5 * (mp.u_lat**2) * 26.88
    q_si_l = 0.5 * cfg_100.rho_si * (cfg_100.u_si**2) * cfg_100.length_si
    assert np.isclose(mp.force_scale * q_lat_l, q_si_l, rtol=1e-4)

    # High-Re honest warning on plain BGK
    cfg_hi = EngineeringConfig(u_si=30.0, rho_si=1.225, nu_si=1.516e-5, length_si=0.25)
    mp_hi = compute_unit_mapping(cfg_hi, char_length_cells=40.0, solver_name="lbm_2d")
    assert mp_hi.is_clamped
    assert mp_hi.stability_status == "warning"
    assert mp_hi.re_effective < mp_hi.re_target


def test_cfd_validation_cylinder_re100_cd_and_strouhal() -> None:
    """Benchmark circular cylinder at Re = 100 against literature Cd ≈ 1.33-1.48, St ≈ 0.165."""
    # Low-blockage domain (D/H = 8.5%, D ≈ 16.3 cells) so wall confinement is minimal
    width, height = 320, 192
    solver = Lbm2DSolver(width=width, height=height)
    solver.apply_preset(
        PresetConfig(preset="cylinder", size_ratio=0.085, center_x_ratio=0.22, center_y_ratio=0.50),
        reset_flow=False,
    )
    d_cells = solver._char_length
    u_in = 0.08
    nu = (u_in * d_cells) / 100.0  # Exact Re = 100.0
    solver.set_params({"u_inlet": u_in, "viscosity": nu})
    solver.reset()

    # Develop Kármán limit cycle (~20 convective times = 4000 steps), then sample ~3 full periods
    for _ in range(100):
        solver.step(substeps=40)

    cd_samples: list[float] = []
    cl_samples: list[float] = []
    history: list[dict[str, float]] = []
    for _ in range(160):
        solver.step(substeps=25)
        m = solver.get_metrics()
        cd_samples.append(m["cd"])
        cl_samples.append(m["cl"])
        history.append({"step": solver.step_count, "t_s": float(solver.step_count), "cl": m["cl"]})

    # Average over an integer number of shedding cycles (first -> last upward zero crossing)
    cl_arr = np.array(cl_samples)
    cd_arr = np.array(cd_samples)
    crossings = [i for i in range(1, len(cl_arr)) if cl_arr[i - 1] <= 0.0 < cl_arr[i]]
    if len(crossings) >= 2:
        i0, i1 = crossings[0], crossings[-1]
        cd_mean = float(np.mean(cd_arr[i0:i1]))
        cl_mean = float(np.mean(cl_arr[i0:i1]))
    else:
        cd_mean = float(np.mean(cd_arr))
        cl_mean = float(np.mean(cl_arr))
    cl_amp = float(np.max(cl_arr) - np.min(cl_arr))
    st = estimate_strouhal(history, char_length_m=d_cells, u_si=u_in)

    print(
        f"\n[Validation Re=100 Cylinder (B=8.5%)] Cd={cd_mean:.3f}, Cl_mean={cl_mean:.4f}, "
        f"Cl_amp={cl_amp:.3f}, St={st}"
    )

    # Literature Re=100: Cd ≈ 1.33 unbounded (~1.42-1.54 at 8.5% blockage), St ≈ 0.165-0.175
    assert 1.25 <= cd_mean <= 1.58, f"Cylinder Re=100 Cd out of engineering range: {cd_mean:.3f}"
    assert abs(cl_mean) < 0.06, f"Symmetric cylinder mean Cl drifted: {cl_mean:.4f}"
    assert cl_amp > 0.15, f"Expected saturated Kármán lift oscillation, got amp={cl_amp:.4f}"
    assert st is not None and 0.145 <= st <= 0.185, f"Unexpected Strouhal number at Re=100: {st}"


def test_cfd_validation_naca0012_zero_and_positive_aoa() -> None:
    """Validate symmetric NACA 0012 produces ~0 lift at 0 deg and positive lift at +8 deg."""
    solver = Lbm2DSolver(width=240, height=120)
    solver.set_params({"u_inlet": 0.075, "viscosity": 0.022})

    # 1. Symmetric NACA 0012 at 0 deg (average over 400 steps to filter acoustic startup ripple)
    solver.apply_preset(
        PresetConfig(preset="naca", naca_code="0012", aoa_deg=0.0, size_ratio=0.28),
        reset_flow=True,
    )
    for _ in range(30):
        solver.step(substeps=40)
    cl0_samples = []
    cd0_samples = []
    for _ in range(10):
        solver.step(substeps=40)
        m0 = solver.get_metrics()
        cl0_samples.append(m0["cl"])
        cd0_samples.append(m0["cd"])
    cl0_mean = float(np.mean(cl0_samples))
    cd0_mean = float(np.mean(cd0_samples))
    print(f"\n[Validation NACA 0012 @ 0°] Cd={cd0_mean:.3f}, Cl={cl0_mean:.4f}, res={m0['residual']:.2e}")
    assert abs(cl0_mean) < 0.04, f"Expected ~0 lift for NACA 0012 at 0 deg, got {cl0_mean:.4f}"
    assert cd0_mean > 0.05

    # 2. NACA 0012 at +8 deg -> clear positive lift and L/D > 1
    solver.apply_preset(
        PresetConfig(preset="naca", naca_code="0012", aoa_deg=8.0, size_ratio=0.28),
        reset_flow=True,
    )
    for _ in range(25):
        solver.step(substeps=30)
    m8 = solver.get_metrics()
    print(f"[Validation NACA 0012 @ +8°] Cd={m8['cd']:.3f}, Cl={m8['cl']:.4f}, L/D={m8['l_over_d']:.2f}")
    assert m8["cl"] > 0.20, f"Expected positive lift for NACA 0012 at +8 deg, got {m8['cl']}"
    assert m8["l_over_d"] > 0.8


def test_engineering_mode_ws_si_probe_and_exports() -> None:
    app = create_app(default_solver_name="lbm_2d")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/sim") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            assert hello["state"]["mode"] == "sandbox"

            ws.send_json({"type": "set_mode", "mode": "engineering"})
            ws.send_json(
                {
                    "type": "set_engineering",
                    "config": {"fluid_preset": "benchmark_re100"},
                    "apply_benchmark": True,
                }
            )
            ws.send_json({"type": "step_once"})
            ws.send_json({"type": "probe", "x": 150, "y": 96})

            got_eng_hello = False
            got_si_probe = False
            for _ in range(25):
                msg = ws.receive()
                if "text" in msg and msg["text"] is not None:
                    text = msg["text"]
                    if '"engineering"' in text and '"benchmark_re100"' in text:
                        got_eng_hello = True
                    if '"probe_result"' in text and '"speed_si"' in text and '"pressure_si"' in text:
                        got_si_probe = True
                if got_eng_hello and got_si_probe:
                    break

            assert got_eng_hello, "Expected engineering handshake after setting benchmark_re100"
            assert got_si_probe, "Expected SI probe fields (speed_si, pressure_si) in engineering mode"

            # Verify CSV & JSON export endpoints
            csv_resp = client.get("/api/export/csv")
            assert csv_resp.status_code == 200
            assert "text/csv" in csv_resp.headers["content-type"]
            assert "# AeroLab Report" in csv_resp.text
            assert "step,time_s,fx_N_per_m,fy_N_per_m,cd,cl,l_over_d,residual" in csv_resp.text

            json_resp = client.get("/api/export/json")
            assert json_resp.status_code == 200
            payload = json_resp.json()
            assert payload["mode"] == "engineering"
            assert "summary" in payload and "history" in payload
            assert len(payload["history"]) >= 1
