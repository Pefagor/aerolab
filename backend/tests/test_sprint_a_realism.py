"""Sprint A realism upgrade tests: physics fixes, smooth 3D CAD/STL meshes, GPU surface Cp, binary streamlines."""

from __future__ import annotations

import struct

import numpy as np
import trimesh
from fastapi.testclient import TestClient

from app.geometry.shapes_3d import MARGIN_YZ, Preset3DConfig, build_preset_mask_3d
from app.geometry.voxelizer_3d import build_preset_display_mesh_3d, voxelize_mesh_bytes
from app.main import create_app
from app.protocol import (
    FRAME_TYPE_FIELD_U8,
    FRAME_TYPE_SURFACE_U8,
    decode_frame,
    encode_surface_u8,
)
from app.runtime import init_taichi
from app.solvers import Lbm3DSolver, StableFluids2DSolver, StableFluids3DSolver
from app.units import EngineeringConfig, compute_unit_mapping


def test_stable_3d_dt_scaling_in_units_and_pressure_forces() -> None:
    """Verify StableFluids3DSolver divides pressure/forces by dt=0.45 and units.dt_s reflects dt=0.45."""
    init_taichi()

    # 1. Physical time step dt_s must include dt_lat = 0.45 for stable_3d
    cfg = EngineeringConfig(u_si=10.0, rho_si=1.225, nu_si=1.516e-5, length_si=0.2)
    mp_lbm = compute_unit_mapping(cfg, char_length_cells=20.0, solver_name="lbm_3d")
    mp_sf = compute_unit_mapping(cfg, char_length_cells=20.0, solver_name="stable_3d")
    expected_dt_sf = (mp_sf.dx_m / cfg.u_si) * mp_sf.u_lat * 0.45
    assert abs(mp_sf.dt_s - expected_dt_sf) / expected_dt_sf < 1e-4
    assert mp_lbm.dt_s > 0.0

    # 2. StableFluids3DSolver produces physical drag (Cd > 0.15) and finite pressure/div metrics
    solver = StableFluids3DSolver(width=64, height=32, depth=32)
    solver.apply_preset_3d(Preset3DConfig(preset="sphere", size_ratio=0.32), reset_flow=True)
    for _ in range(12):
        solver.step(substeps=2)
    metrics = solver.get_metrics()
    assert np.isfinite(metrics["cd"]) and metrics["cd"] > 0.15
    assert np.isfinite(metrics["max_div"]) and metrics["max_div"] >= 0.0
    # Verify slice & probe pressure are finite and consistent
    sl = solver.get_slice("pressure", as_float32=True)
    assert sl.data_f32 is not None and np.all(np.isfinite(sl.data_f32))
    pr = solver.probe(16, 16)
    assert np.isfinite(pr["pressure"])


def test_stable_2d_post_projection_divergence_residual() -> None:
    """Verify StableFluids2DSolver.get_metrics() reports true post-projection max_div."""
    init_taichi()
    solver = StableFluids2DSolver(width=128, height=64)
    solver.step(substeps=8)
    metrics = solver.get_metrics()
    assert "max_div" in metrics
    assert np.isfinite(metrics["max_div"])
    # Post-projection divergence after 36 Jacobi iterations is small compared to pre-projection spike
    assert metrics["max_div"] < 0.25


def test_smooth_cad_preset_display_meshes_and_ahmed_ground_clearance() -> None:
    """Verify all 6 built-in 3D CAD display meshes have smooth unit normals & grounded Ahmed Body."""
    nx, ny, nz = 96, 48, 48
    for preset_name in ("sphere", "wing", "ahmed", "rocket", "cylinder", "box"):
        cfg = Preset3DConfig(
            preset=preset_name,
            pitch_deg=8.0 if preset_name == "wing" else 0.0,
            size_ratio=0.34,
        )
        pos, norm = build_preset_display_mesh_3d(nx, ny, nz, cfg)
        assert pos.ndim == 2 and pos.shape[1] == 3
        assert pos.shape == norm.shape
        assert pos.shape[0] > 30 and pos.shape[0] % 3 == 0
        assert np.all(np.isfinite(pos)) and np.all(np.isfinite(norm))
        lens = np.linalg.norm(norm, axis=1)
        assert np.allclose(lens, 1.0, atol=1e-4), f"Non-unit normals for {preset_name}"
        # Centered tunnel bounds [-nx/2..nx/2, -ny/2..ny/2, -nz/2..nz/2]
        assert float(pos[:, 0].min()) > -nx * 0.5
        assert float(pos[:, 0].max()) < nx * 0.5

        if preset_name == "ahmed":
            # Authentic ground clearance: bottom sits near floor y = -ny/2 + MARGIN_YZ + clearance
            y_floor = -ny * 0.5
            y_min = float(pos[:, 1].min())
            assert y_floor + MARGIN_YZ * 0.5 < y_min < y_floor + 10.0
            # Voxel mask also sits near floor (not floating at vertical midpoint!)
            vox = build_preset_mask_3d(nx, ny, nz, cfg)
            occ_y = np.where(vox.mask.any(axis=(0, 2)))[0]
            assert int(occ_y.min()) <= MARGIN_YZ + 5


def test_uploaded_stl_preserves_smooth_display_mesh() -> None:
    """Verify voxelize_mesh_bytes keeps the smooth uploaded STL triangle mesh for rendering."""
    nx, ny, nz = 96, 48, 48
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    stl_bytes = sphere.export(file_type="stl")
    assert isinstance(stl_bytes, bytes)

    geom = voxelize_mesh_bytes(stl_bytes, "smooth_sphere.stl", nx, ny, nz, size_ratio=0.32)
    assert geom.display_positions is not None and geom.display_normals is not None
    assert geom.display_positions.shape == geom.display_normals.shape
    # icosphere(subdivisions=3) has 1280 faces -> 3840 vertices
    assert geom.display_positions.shape[0] == len(sphere.faces) * 3
    lens = np.linalg.norm(geom.display_normals, axis=1)
    assert np.allclose(lens, 1.0, atol=1e-4)


def test_surface_u8_protocol_and_gpu_surface_cp_sampling() -> None:
    """Verify FRAME_TYPE_SURFACE_U8 roundtrip and live GPU surface Cp sampling on a 3D wing."""
    init_taichi()

    # 1. Binary protocol encode/decode roundtrip
    sample = np.array([0, 64, 128, 192, 255], dtype=np.uint8)
    raw = encode_surface_u8(
        sample,
        step=42,
        mode_id=0,
        min_val=-1.6,
        max_val=1.2,
        compute_ms=2.5,
        seq=7,
    )
    decoded = decode_frame(raw)
    assert decoded.frame_type == FRAME_TYPE_SURFACE_U8
    assert decoded.width == 5 and decoded.height == 1
    assert decoded.step == 42 and decoded.field_id == 0
    assert abs(decoded.min_val - (-1.6)) < 1e-5
    assert abs(decoded.max_val - 1.2) < 1e-5
    assert np.array_equal(decoded.payload, sample)

    # 2. Live GPU surface Cp sampling on 3D NACA 2412 finite wing at AoA = +8 deg
    nx, ny, nz = 64, 32, 32
    solver = Lbm3DSolver(width=nx, height=ny, depth=nz)
    cfg = Preset3DConfig(preset="wing", naca_code="2412", pitch_deg=8.0, size_ratio=0.32)
    solver.apply_preset_3d(cfg, reset_flow=True)
    pos, norm = build_preset_display_mesh_3d(nx, ny, nz, cfg)
    solver.set_display_mesh(pos, norm)

    for _ in range(15):
        solver.step(substeps=4)

    res_cp = solver.get_surface_scalar_u8("cp")
    assert res_cp is not None
    cp_u8, cp_min, cp_max = res_cp
    assert cp_u8.shape == (pos.shape[0],)
    assert cp_min < 0.0 < cp_max
    # Leading-edge stagnation (+Cp) vs upper suction (-Cp) must yield non-trivial surface variation!
    assert int(cp_u8.max()) - int(cp_u8.min()) > 20

    res_spd = solver.get_surface_scalar_u8("speed")
    assert res_spd is not None
    spd_u8, s_min, s_max = res_spd
    assert spd_u8.shape == (pos.shape[0],)
    assert s_min == 0.0 and s_max > 1.0
    assert int(spd_u8.max()) - int(spd_u8.min()) > 15


def test_ws_surface_cp_streaming_and_binary_streamlines_endpoint() -> None:
    """Verify WebSocket streams FRAME_TYPE_SURFACE_U8 and /api/3d/streamlines-bin decodes cleanly."""
    app = create_app(default_solver_name="lbm_2d")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/sim") as ws:
            hello = ws.receive_json()
            assert hello["state"]["surface_mode"] == "cp"

            ws.send_json({"type": "set_params", "params": {"paused": True}})
            ws.send_json({"type": "set_solver", "solver": "lbm_3d"})
            ws.send_json({"type": "step_once"})

            got_field = False
            got_surface = False
            surface_len = 0
            for _ in range(40):
                msg = ws.receive()
                if "bytes" in msg and msg["bytes"] is not None:
                    frame = decode_frame(msg["bytes"])
                    if frame.frame_type == FRAME_TYPE_FIELD_U8:
                        got_field = True
                    elif frame.frame_type == FRAME_TYPE_SURFACE_U8:
                        got_surface = True
                        surface_len = frame.width
                if got_field and got_surface:
                    break
            assert got_field and got_surface, "Expected field slice and surface Cp binary frames"

            # Smooth CAD obstacle mesh vertex count must exactly match FRAME_TYPE_SURFACE_U8 length!
            mesh_resp = client.get("/api/3d/obstacle-mesh")
            assert mesh_resp.status_code == 200
            assert mesh_resp.headers["x-mesh-mode"] == "smooth"
            (n_verts,) = struct.unpack_from("<I", mesh_resp.content, 0)
            assert n_verts == surface_len and n_verts > 100

            # Optional ?voxel=true still works for voxel fallback inspection
            vox_resp = client.get("/api/3d/obstacle-mesh?voxel=true")
            assert vox_resp.status_code == 200
            assert vox_resp.headers["x-mesh-mode"] == "voxel"

            # Binary 3D streamlines endpoint
            sl_resp = client.get("/api/3d/streamlines-bin?rows=4&cols=4&steps=48")
            assert sl_resp.status_code == 200
            buf = sl_resp.content
            gx, gy, gz, n_lines = struct.unpack_from("<IIII", buf, 0)
            assert (gx, gy, gz) == (96, 48, 48)
            assert n_lines == 16
            lengths = np.frombuffer(buf, dtype="<u4", count=n_lines, offset=16)
            total_pts = int(lengths.sum())
            assert total_pts > n_lines * 5
            expected_len = 16 + n_lines * 4 + total_pts * 16
            assert len(buf) == expected_len
            pts = np.frombuffer(buf, dtype="<f4", count=total_pts * 4, offset=16 + n_lines * 4)
            assert np.all(np.isfinite(pts))


def test_panel_to_viscous_solver_switch_keeps_center_aligned_and_params_synced() -> None:
    """Verify switching Panel2D -> StableFluids2D/Lbm2D never leaks x=0.44 or misaligns obstacle."""
    app = create_app(default_solver_name="lbm_2d")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/sim") as ws:
            ws.receive_json()  # initial hello
            ws.send_json({"type": "set_params", "params": {"paused": True}})

            # Switch to Panel2D (places body at x=0.44) and verify center_x_ratio is reported
            ws.send_json({"type": "set_solver", "solver": "panel_2d"})
            panel_hello = None
            for _ in range(25):
                msg = ws.receive()
                if "text" in msg and msg["text"] and '"panel_2d"' in msg["text"] and '"hello"' in msg["text"]:
                    import json as _json
                    panel_hello = _json.loads(msg["text"])
                    break
            assert panel_hello is not None
            assert abs(panel_hello["state"]["params"]["center_x_ratio"] - 0.44) < 0.02

            # Switch from Panel2D -> StableFluids2D: must restore viscous x=0.28 and report it!
            ws.send_json({"type": "set_solver", "solver": "stable_2d"})
            sf_hello = None
            sf_obs = None
            for _ in range(30):
                msg = ws.receive()
                if "text" in msg and msg["text"] and '"stable_2d"' in msg["text"] and '"hello"' in msg["text"]:
                    import json as _json
                    sf_hello = _json.loads(msg["text"])
                elif sf_hello is not None and "bytes" in msg and msg["bytes"] is not None:
                    fr = decode_frame(msg["bytes"])
                    if fr.frame_type == 3:  # FRAME_TYPE_OBSTACLE_U8 sent right after hello
                        sf_obs = fr.payload
                if sf_hello is not None and sf_obs is not None:
                    break
            assert sf_hello is not None and sf_obs is not None
            cx_ratio = sf_hello["state"]["params"]["center_x_ratio"]
            assert abs(cx_ratio - 0.28) < 0.01
            # Verify actual mask horizontal center matches reported center_x_ratio!
            cols = np.where(sf_obs.any(axis=0))[0]
            mask_cx = 0.5 * (float(cols.min()) + float(cols.max()) + 1.0)
            assert abs(mask_cx - cx_ratio * sf_obs.shape[1]) < 2.0


def test_stable_2d_512x256_low_viscosity_no_backflow_or_runaway() -> None:
    """Verify StableFluids2D at 512x256 + nu=0.002 + eps=0.35 has zero backflow and bounded flow."""
    init_taichi()
    solver = StableFluids2DSolver(width=512, height=256)
    solver.set_params({"u_inlet": 1.4, "viscosity": 0.002, "vorticity_eps": 0.35})
    for _ in range(120):
        solver.step(substeps=3)

    m = solver.get_metrics()
    ux = solver._ux_bufs[solver._vel_idx].to_numpy()
    assert float(ux[-1, :].min()) >= -1e-6, f"Right outlet backflow detected: {ux[-1, :].min()}"
    assert 1.5 < m["max_speed"] < 3.6, f"Runaway velocity in StableFluids2D: {m['max_speed']}"
    assert m["max_div"] < 0.25, f"Excessive divergence at 512x256: {m['max_div']}"
    assert 0.5 < m["cd"] < 2.5, f"Unphysical Cd at 512x256: {m['cd']}"

