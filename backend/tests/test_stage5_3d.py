"""Stage 5 verification tests: 3D GPU solvers (D3Q19 LBM + LES & 3D Stable Fluids).

Verifies:
1. 3D voxel obstacle presets (sphere, finite NACA wing, Ahmed body, box, cylinder) & slice layouts.
2. Binary WebSocket protocol roundtrip for GPU 3D tracer particles (FRAME_TYPE_PARTICLES_F32).
3. 3D LBM (D3Q19 + Traceless MRT + Smagorinsky LES): sphere symmetry (Cl ≈ 0, Cs ≈ 0, Cd > 0),
   finite wing lift (Cl > 0) & wingtip streamwise vorticity (ω_x on YZ slice), GPU particles & streamlines.
4. 3D Stable Fluids: pressure projection, stability, slices, 3D forces, GPU particles & streamlines.
5. Live WebSocket switching (2D <-> 3D), slice plane switching, 3D presets, SI 3D exports & 3D REST APIs.
"""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.geometry.shapes_3d import (
    Preset3DConfig,
    build_preset_mask_3d,
    extract_obstacle_slice_display,
)
from app.main import create_app
from app.protocol import (
    FRAME_TYPE_FIELD_U8,
    FRAME_TYPE_OBSTACLE_U8,
    FRAME_TYPE_PARTICLES_F32,
    HEADER_SIZE,
    decode_frame,
    encode_particles_f32,
)
from app.solvers import Lbm3DSolver, StableFluids3DSolver


def test_3d_voxel_presets_and_slice_orientations() -> None:
    nx, ny, nz = 96, 48, 48

    # Sphere must be perfectly symmetric across Y and Z
    sph = build_preset_mask_3d(nx, ny, nz, Preset3DConfig(preset="sphere", size_ratio=0.32))
    assert sph.solid_cells > 500
    assert sph.frontal_area > 100
    assert np.array_equal(sph.mask, sph.mask[:, ::-1, :])
    assert np.array_equal(sph.mask, sph.mask[:, :, ::-1])

    # Slice display orientations must match (ny, nx), (nz, nx), (ny, nz)
    s_xy = extract_obstacle_slice_display(sph.mask, "xy", nz // 2)
    s_xz = extract_obstacle_slice_display(sph.mask, "xz", ny // 2)
    s_yz = extract_obstacle_slice_display(sph.mask, "yz", int(round(0.28 * nx)))
    assert s_xy.shape == (ny, nx) and int(s_xy.sum()) > 50
    assert s_xz.shape == (nz, nx) and int(s_xz.sum()) > 50
    assert s_yz.shape == (ny, nz) and int(s_yz.sum()) > 50

    # Other 3D shapes build cleanly with positive solid counts and boundary margins
    for preset_name in ("wing", "ahmed", "box", "cylinder"):
        geom = build_preset_mask_3d(
            nx, ny, nz, Preset3DConfig(preset=preset_name, pitch_deg=8.0, yaw_deg=5.0)
        )
        assert geom.solid_cells > 200, f"Preset {preset_name} produced too few voxels"
        assert geom.ref_area > 50.0
        assert int(geom.mask[:4].sum()) == 0
        assert int(geom.mask[-4:].sum()) == 0

    empty = build_preset_mask_3d(nx, ny, nz, Preset3DConfig(preset="empty"))
    assert empty.solid_cells == 0


def test_particles_protocol_roundtrip() -> None:
    pts = np.array(
        [[10.5, 24.0, 24.0, 0.08], [30.25, 20.5, 18.0, 0.11], [50.0, 28.0, 30.0, 0.09]],
        dtype=np.float32,
    )
    raw = encode_particles_f32(pts, step=120, compute_ms=4.2, seq=9)
    assert len(raw) == HEADER_SIZE + pts.size * 4
    decoded = decode_frame(raw)
    assert decoded.frame_type == FRAME_TYPE_PARTICLES_F32
    assert decoded.width == 3 and decoded.height == 4
    assert decoded.step == 120 and decoded.seq == 9
    assert np.allclose(decoded.payload, pts, atol=1e-6)


def test_lbm_3d_sphere_symmetry_slices_particles_and_streamlines() -> None:
    solver = Lbm3DSolver(width=96, height=48, depth=48, u_inlet=0.08, viscosity=0.008)
    solver.apply_preset_3d(Preset3DConfig(preset="sphere", size_ratio=0.32), reset_flow=True)

    particles_before = solver.get_particles().copy()
    for _ in range(30):
        ms = solver.step(substeps=4)
        assert ms >= 0.0

    metrics = solver.get_metrics()
    print(
        f"\n[3D LBM Sphere 96x48x48] Cd={metrics['cd']:.3f}, Cl={metrics['cl']:.4f}, "
        f"Cs={metrics['cs']:.4f}, max_nu_t={metrics['max_nu_t']:.5f}, res={metrics['residual']:.2e}"
    )

    assert metrics["max_speed"] > 0.05 and metrics["max_speed"] < 0.30
    assert metrics["max_nu_t"] > 0.0, "Smagorinsky LES should produce non-zero eddy viscosity"
    assert metrics["cd"] > 0.25, f"Expected positive 3D drag on sphere, got {metrics['cd']}"
    assert abs(metrics["cl"]) < 0.05, f"Sphere should have ~0 lift, got {metrics['cl']}"
    assert abs(metrics["cs"]) < 0.05, f"Sphere should have ~0 side force, got {metrics['cs']}"

    # Orthogonal GPU slices + all 4 fields
    for field_name in ("vorticity", "speed", "pressure", "q_criterion"):
        sl_xy = solver.get_slice(field_name, axis="xy", pos=0.5)
        sl_xz = solver.get_slice(field_name, axis="xz", pos=0.5)
        sl_yz = solver.get_slice(field_name, axis="yz", pos=0.45)
        assert sl_xy.data_u8 is not None and sl_xy.data_u8.shape == (48, 96)
        assert sl_xz.data_u8 is not None and sl_xz.data_u8.shape == (48, 96)
        assert sl_yz.data_u8 is not None and sl_yz.data_u8.shape == (48, 48)

    # GPU tracer particles advect cleanly and remain finite inside domain
    particles_after = solver.get_particles()
    assert particles_after.shape == particles_before.shape
    assert np.all(np.isfinite(particles_after))
    assert float(np.mean(np.abs(particles_after[:, 0] - particles_before[:, 0]))) > 0.5
    assert float(particles_after[:, 3].max()) > 0.04

    # GPU RK2 3D streamlines
    lines = solver.get_streamlines(n_rows=4, n_cols=4, max_steps=48, step_len=1.5)
    assert len(lines) >= 12
    assert all(line.ndim == 2 and line.shape[1] == 4 and len(line) >= 5 for line in lines)
    assert all(np.all(np.isfinite(line)) for line in lines)

    # Full 3D volume extraction on demand
    vol = solver.get_volume_f32("speed")
    assert vol.shape == (96, 48, 48) and vol.dtype == np.float32
    assert np.all(np.isfinite(vol))
    assert float(vol.max()) > 0.06


def test_lbm_3d_finite_wing_lift_and_wingtip_vortices() -> None:
    solver = Lbm3DSolver(width=96, height=48, depth=48, u_inlet=0.08, viscosity=0.006)
    solver.apply_preset_3d(
        Preset3DConfig(
            preset="wing",
            naca_code="2412",
            pitch_deg=10.0,
            yaw_deg=0.0,
            size_ratio=0.30,
            span_ratio=0.62,
        ),
        reset_flow=True,
    )
    # Advance ~1.1 convective chord lengths so the starting vortex sheds and lift develops
    for _ in range(40):
        solver.step(substeps=10)

    metrics = solver.get_metrics()
    # Downstream YZ cross-section behind trailing edge should show wingtip streamwise vorticity ω_x
    yz_vort = solver.get_slice("vorticity", axis="yz", pos=0.62, as_float32=True)
    assert yz_vort.data_f32 is not None
    max_wx = float(np.max(np.abs(yz_vort.data_f32)))
    print(
        f"[3D LBM Wing NACA 2412 +10°] Cd={metrics['cd']:.3f}, Cl={metrics['cl']:.4f}, "
        f"Cs={metrics['cs']:.4f}, L/D={metrics['l_over_d']:.2f}, max|ω_x|={max_wx:.5f}"
    )

    assert metrics["cl"] > 0.15, f"Expected positive 3D wing lift, got {metrics['cl']}"
    assert abs(metrics["cs"]) < 0.08, f"Expected near-zero side force at 0° yaw, got {metrics['cs']}"
    assert max_wx > 0.002, f"Expected wingtip streamwise vorticity on YZ slice, got {max_wx}"


def test_stable_fluids_3d_projection_slices_forces_and_particles() -> None:
    solver = StableFluids3DSolver(width=64, height=32, depth=32, u_inlet=1.2, viscosity=0.015)
    solver.apply_preset_3d(Preset3DConfig(preset="sphere", size_ratio=0.34), reset_flow=True)

    for _ in range(12):
        ms = solver.step(substeps=1)
        assert ms >= 0.0

    m = solver.get_metrics()
    print(
        f"[3D Stable Fluids Sphere 64x32x32] Cd={m['cd']:.3f}, Cl={m['cl']:.4f}, "
        f"Cs={m['cs']:.4f}, max_u={m['max_speed']:.3f}, max_div={m['max_div']:.2e}"
    )
    assert np.isfinite(m["max_speed"]) and 0.5 < m["max_speed"] < 8.0
    assert m["cd"] > 0.1
    assert abs(m["cl"]) < 0.05
    assert abs(m["cs"]) < 0.05

    assert solver.get_slice("vorticity", axis="xy").data_u8.shape == (32, 64)
    assert solver.get_slice("speed", axis="xz").data_u8.shape == (32, 64)
    assert solver.get_slice("q_criterion", axis="yz").data_u8.shape == (32, 32)
    assert solver.get_particles().shape == (1536, 4)
    assert len(solver.get_streamlines(n_rows=3, n_cols=3, max_steps=24)) >= 6

    # Probe works on all 3 axes
    p = solver.probe(32, 16)
    assert "x" in p and "y" in p and "z" in p and "uz" in p


def test_ws_3d_solver_switching_slices_presets_and_rest_apis() -> None:
    app = create_app(default_solver_name="lbm_2d")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/sim") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            solver_names = {s["name"] for s in hello["available_solvers"]}
            assert "lbm_3d" in solver_names and "stable_3d" in solver_names

            # Pause and switch to 3D LBM (D3Q19 + LES)
            ws.send_json({"type": "set_params", "params": {"paused": True}})
            ws.send_json({"type": "set_solver", "solver": "lbm_3d"})

            got_3d_hello = False
            for _ in range(15):
                msg = ws.receive()
                if "text" in msg and msg["text"] is not None:
                    if '"lbm_3d"' in msg["text"] and '"dimension": 3' in msg["text"].replace(
                        '"dimension":3', '"dimension": 3'
                    ):
                        got_3d_hello = True
                        break
            assert got_3d_hello, "Expected hello handshake for lbm_3d"

            # Switch to YZ slice and wing preset, step once in engineering mode
            ws.send_json({"type": "set_mode", "mode": "engineering"})
            ws.send_json(
                {
                    "type": "set_preset_3d",
                    "preset_3d": "wing",
                    "naca_code": "2412",
                    "pitch_deg": 8.0,
                    "yaw_deg": 0.0,
                }
            )
            ws.send_json({"type": "set_params", "params": {"slice_axis": "yz", "slice_pos": 0.55}})
            ws.send_json({"type": "step_once"})

            got_yz_obs = False
            got_yz_field = False
            for _ in range(30):
                msg = ws.receive()
                if "bytes" in msg and msg["bytes"] is not None:
                    frame = decode_frame(msg["bytes"])
                    if frame.frame_type == FRAME_TYPE_OBSTACLE_U8 and frame.width == 48 and frame.height == 48:
                        got_yz_obs = True
                    if frame.frame_type == FRAME_TYPE_FIELD_U8 and frame.width == 48 and frame.height == 48:
                        got_yz_field = True
                if got_yz_obs and got_yz_field:
                    break
            assert got_yz_obs and got_yz_field, "Expected 48x48 YZ binary obstacle & field frames"

            # Verify 3D REST endpoints & 3D CSV/JSON reports
            p_resp = client.get("/api/3d/particles")
            assert p_resp.status_code == 200
            p_body = p_resp.json()
            assert p_body["grid"] == [96, 48, 48] and p_body["count"] == 1536

            s_resp = client.get("/api/3d/streamlines?rows=3&cols=3&steps=24")
            assert s_resp.status_code == 200
            assert s_resp.json()["count"] >= 6

            v_resp = client.get("/api/3d/volume?field=speed")
            assert v_resp.status_code == 200
            assert v_resp.headers["x-grid-shape"] == "96,48,48"
            assert len(v_resp.content) == 96 * 48 * 48 * 4

            csv_resp = client.get("/api/export/csv")
            assert csv_resp.status_code == 200
            assert "step,time_s,fx_N,fy_N,fz_N,cd,cl,cs,l_over_d,residual" in csv_resp.text

            json_resp = client.get("/api/export/json")
            assert json_resp.status_code == 200
            assert json_resp.json()["summary"]["force_units"] == "Н"

            # Switch to 3D Stable Fluids and back to 2D LBM cleanly
            ws.send_json({"type": "set_solver", "solver": "stable_3d"})
            ws.send_json({"type": "set_solver", "solver": "lbm_2d"})
            back_to_2d = False
            for _ in range(25):
                msg = ws.receive()
                if "text" in msg and msg["text"] is not None:
                    if '"lbm_2d"' in msg["text"] and '"hello"' in msg["text"]:
                        back_to_2d = True
                        break
            assert back_to_2d, "Expected clean switch back to 2D lbm_2d"
