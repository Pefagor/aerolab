"""Stage 6 verification tests: STL/OBJ voxelizer, exposed surface mesh, VTK .vti export & 3D APIs."""

from __future__ import annotations

import base64
import struct
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
from fastapi.testclient import TestClient

from app.export_vtk import build_vtk_image_data_vti
from app.geometry.shapes_3d import Preset3DConfig, build_preset_mask_3d
from app.geometry.voxelizer_3d import extract_obstacle_surface_mesh, voxelize_mesh_bytes
from app.main import create_app
from app.protocol import FRAME_TYPE_FIELD_U8, FRAME_TYPE_PARTICLES_F32, decode_frame


def test_rocket_preset_and_roll_rotation() -> None:
    nx, ny, nz = 96, 48, 48
    rocket0 = build_preset_mask_3d(
        nx, ny, nz, Preset3DConfig(preset="rocket", size_ratio=0.34, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0)
    )
    assert rocket0.solid_cells > 400
    assert rocket0.frontal_area > 50
    # At 0° pitch/yaw/roll, cruciform rocket is symmetric across both Y and Z
    assert np.array_equal(rocket0.mask, rocket0.mask[:, ::-1, :])
    assert np.array_equal(rocket0.mask, rocket0.mask[:, :, ::-1])

    # Rolling 45° rotates the 4 tail fins from +-Y/+-Z onto the diagonals
    rocket45 = build_preset_mask_3d(
        nx, ny, nz, Preset3DConfig(preset="rocket", size_ratio=0.34, roll_deg=45.0)
    )
    assert rocket45.solid_cells > 400
    assert not np.array_equal(rocket0.mask, rocket45.mask)


def test_stl_and_obj_voxelization_and_surface_mesh() -> None:
    nx, ny, nz = 96, 48, 48

    # 1. Binary STL sphere -> voxelized solid volume with filled interior
    sphere_mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    stl_bytes = sphere_mesh.export(file_type="stl")
    assert isinstance(stl_bytes, bytes)

    geom_stl = voxelize_mesh_bytes(stl_bytes, "test_sphere.stl", nx, ny, nz, size_ratio=0.34)
    assert geom_stl.mask.shape == (nx, ny, nz)
    assert geom_stl.solid_cells > 400
    assert geom_stl.frontal_area > 60
    # Center of sphere should be filled solid (not hollow shell)
    cx = int(round(0.28 * nx))
    assert geom_stl.mask[cx, ny // 2, nz // 2] == 1

    # 2. ASCII OBJ elongated box rotated by pitch/yaw/roll
    box_mesh = trimesh.creation.box(extents=[2.0, 0.5, 1.0])
    obj_str = box_mesh.export(file_type="obj")
    obj_bytes = obj_str.encode("utf-8") if isinstance(obj_str, str) else obj_str

    geom_obj0 = voxelize_mesh_bytes(obj_bytes, "wing_box.obj", nx, ny, nz, size_ratio=0.36)
    geom_obj_rot = voxelize_mesh_bytes(
        obj_bytes, "wing_box.obj", nx, ny, nz, pitch_deg=15.0, yaw_deg=10.0, roll_deg=20.0, size_ratio=0.36
    )
    assert geom_obj0.solid_cells > 300 and geom_obj_rot.solid_cells > 300
    assert not np.array_equal(geom_obj0.mask, geom_obj_rot.mask)

    # 3. Exposed-face triangle surface mesh extraction for Three.js
    pos, norm = extract_obstacle_surface_mesh(geom_stl.mask)
    assert pos.ndim == 2 and pos.shape[1] == 3
    assert pos.shape == norm.shape
    assert pos.shape[0] > 0 and pos.shape[0] % 3 == 0
    assert np.all(np.isfinite(pos)) and np.all(np.isfinite(norm))
    norm_lens = np.linalg.norm(norm, axis=1)
    assert np.allclose(norm_lens, 1.0, atol=1e-5)


def test_vtk_vti_xml_export_structure_and_binary_decode() -> None:
    nx, ny, nz = 12, 8, 6
    speed = np.arange(nx * ny * nz, dtype=np.float32).reshape((nx, ny, nz)) * 0.1
    pressure = np.linspace(-1.0, 1.0, nx * ny * nz, dtype=np.float32).reshape((nx, ny, nz))
    q_crit = np.zeros((nx, ny, nz), dtype=np.float32)
    q_crit[4, 3, 2] = 2.5
    obs = np.zeros((nx, ny, nz), dtype=np.uint8)
    obs[5, 4, 3] = 1

    vti_bytes = build_vtk_image_data_vti(
        nx,
        ny,
        nz,
        spacing=0.005,
        fields={"speed": speed, "pressure": pressure, "q_criterion": q_crit},
        obstacle=obs,
    )

    root = ET.fromstring(vti_bytes)
    assert root.tag == "VTKFile"
    assert root.attrib["type"] == "ImageData"
    img = root.find("ImageData")
    assert img is not None
    assert img.attrib["WholeExtent"] == f"0 {nx - 1} 0 {ny - 1} 0 {nz - 1}"
    assert "0.005" in img.attrib["Spacing"]

    arrays = {el.attrib["Name"]: el for el in root.findall(".//DataArray")}
    assert set(arrays.keys()) == {"speed", "pressure", "q_criterion", "obstacle"}

    # Decode binary base64 speed array and verify VTK X-fastest (nz, ny, nx) order
    raw_speed = base64.b64decode((arrays["speed"].text or "").strip())
    (byte_len,) = struct.unpack_from("<I", raw_speed, 0)
    assert byte_len == nx * ny * nz * 4
    decoded = np.frombuffer(raw_speed, dtype="<f4", offset=4).reshape((nz, ny, nx))
    assert np.allclose(decoded.transpose(2, 1, 0), speed, atol=1e-6)

    # Decode obstacle uint8 array
    raw_obs = base64.b64decode((arrays["obstacle"].text or "").strip())
    (obs_len,) = struct.unpack_from("<I", raw_obs, 0)
    assert obs_len == nx * ny * nz
    decoded_obs = np.frombuffer(raw_obs, dtype=np.uint8, offset=4).reshape((nz, ny, nx))
    assert decoded_obs[3, 4, 5] == 1  # (k=3, j=4, i=5)


def test_api_upload_mesh_obstacle_mesh_vti_and_ws_particles() -> None:
    app = create_app(default_solver_name="lbm_2d")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/sim") as ws:
            hello = ws.receive_json()
            assert hello["stage"] == 6

            ws.send_json({"type": "set_params", "params": {"paused": True}})
            ws.send_json({"type": "set_solver", "solver": "lbm_3d"})
            ws.send_json({"type": "step_once"})

            # Verify live binary WebSocket delivers BOTH 2D slice AND 3D GPU particles
            got_field = False
            got_particles = False
            for _ in range(30):
                msg = ws.receive()
                if "bytes" in msg and msg["bytes"] is not None:
                    frame = decode_frame(msg["bytes"])
                    if frame.frame_type == FRAME_TYPE_FIELD_U8:
                        got_field = True
                    elif frame.frame_type == FRAME_TYPE_PARTICLES_F32:
                        got_particles = True
                        assert frame.width == 1536 and frame.height == 4
                        assert np.all(np.isfinite(frame.payload))
                if got_field and got_particles:
                    break
            assert got_field and got_particles, "Expected both field slice and 3D particles binary frames"

            # Upload a binary STL mesh via multipart POST
            stl_bytes = trimesh.creation.cone(radius=0.6, height=2.2, sections=24).export(
                file_type="stl"
            )
            up_resp = client.post(
                "/api/3d/upload-mesh",
                files={"file": ("nose_cone.stl", stl_bytes, "application/octet-stream")},
            )
            assert up_resp.status_code == 200, up_resp.text
            up_body = up_resp.json()
            assert up_body["status"] == "ok"
            assert up_body["mesh"]["filename"] == "nose_cone.stl"
            assert up_body["mesh"]["solid_cells"] > 200
            assert up_body["mesh"]["frontal_area"] > 40

            # Fetch exposed-face obstacle surface mesh for Three.js
            mesh_resp = client.get("/api/3d/obstacle-mesh")
            assert mesh_resp.status_code == 200
            assert mesh_resp.headers["x-grid-shape"] == "96,48,48"
            raw_mesh = mesh_resp.content
            (n_verts,) = struct.unpack_from("<I", raw_mesh, 0)
            assert n_verts > 100 and n_verts % 3 == 0
            assert len(raw_mesh) == 4 + n_verts * 3 * 4 * 2

            # Export full 3D VTK (.vti) volume for ParaView
            vti_resp = client.get("/api/export/vti")
            assert vti_resp.status_code == 200
            assert ".vti" in vti_resp.headers["content-disposition"]
            root = ET.fromstring(vti_resp.content)
            assert root.attrib["type"] == "ImageData"
            img = root.find("ImageData")
            assert img is not None and img.attrib["WholeExtent"] == "0 95 0 47 0 47"
