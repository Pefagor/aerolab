"""3D mesh import (.stl / .obj), voxelization (trimesh + scipy), and surface mesh extraction.

Provides:
- ``voxelize_mesh_bytes``: loads binary/ASCII STL or OBJ meshes, normalizes scale, applies
  Pitch/Yaw/Roll rotations, voxelizes + fills interior voids, and computes exact frontal area A_ref.
- ``extract_obstacle_surface_mesh``: vectorized exposed-face triangle mesh generator for any
  ``(nx, ny, nz)`` voxel mask, ready for shaded Three.js WebGL rendering.
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
from scipy import ndimage
import trimesh

from app.geometry.shapes_3d import (
    MARGIN_X_IN,
    MARGIN_X_OUT,
    MARGIN_YZ,
    VoxelGeometry3D,
)


def _rotation_matrix_euler(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    """Build 4x4 forward rotation matrix matching ``shapes_3d`` Euler sign conventions.

    Order: Roll (X) -> Pitch (Z, nose up = clockwise -pitch) -> Yaw (Y).
    """
    rr = math.radians(roll_deg)
    rp = math.radians(-pitch_deg)
    ry = math.radians(yaw_deg)

    cr, sr = math.cos(rr), math.sin(rr)
    cp, sp = math.cos(rp), math.sin(rp)
    cy, sy = math.cos(ry), math.sin(ry)

    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    rz_m = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)

    rot3 = ry_m @ rz_m @ rx_m
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot3
    return mat


def voxelize_mesh_bytes(
    raw_bytes: bytes,
    filename: str,
    nx: int,
    ny: int,
    nz: int,
    *,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
    size_ratio: float = 0.34,
    center_x_ratio: float = 0.28,
    center_y_ratio: float = 0.50,
    center_z_ratio: float = 0.50,
) -> VoxelGeometry3D:
    """Load an STL/OBJ mesh from bytes and voxelize it into a ``(nx, ny, nz)`` uint8 mask."""
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in ("stl", "obj", "ply", "off"):
        raise ValueError(f"Unsupported 3D mesh format '.{ext}'. Use .stl or .obj.")

    loaded = trimesh.load(io.BytesIO(raw_bytes), file_type=ext, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        if not geoms:
            raise ValueError("Uploaded 3D file contains no mesh geometry.")
        mesh = trimesh.util.concatenate(geoms)
    else:
        mesh = loaded

    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Uploaded file did not produce a valid triangle mesh.")

    mesh = mesh.copy()
    bounds = mesh.bounds  # shape (2, 3)
    extents = bounds[1] - bounds[0]
    max_extent = float(np.max(extents))
    if not math.isfinite(max_extent) or max_extent <= 1e-9:
        raise ValueError("Uploaded 3D mesh has zero bounding-box extent.")

    # Center at bounding-box midpoint
    mesh.apply_translation(-0.5 * (bounds[0] + bounds[1]))

    # Scale so largest dimension fits nicely inside tunnel according to size_ratio
    size_r = float(np.clip(size_ratio, 0.14, 0.55))
    target_extent = min(float(nx) * 0.44, float(min(ny, nz)) * (size_r * 2.2))
    target_extent = max(8.0, target_extent)
    mesh.apply_scale(target_extent / max_extent)

    # Apply Pitch / Yaw / Roll orientation
    if abs(pitch_deg) > 1e-6 or abs(yaw_deg) > 1e-6 or abs(roll_deg) > 1e-6:
        mesh.apply_transform(_rotation_matrix_euler(pitch_deg, yaw_deg, roll_deg))

    # Clamp scale if rotation caused the mesh to exceed safe Y/Z tunnel clearance
    rot_ext = mesh.bounds[1] - mesh.bounds[0]
    max_y = float(ny - 2 * MARGIN_YZ - 2)
    max_z = float(nz - 2 * MARGIN_YZ - 2)
    max_x = float(nx - MARGIN_X_IN - MARGIN_X_OUT - 4)
    fit_scale = min(
        1.0,
        max_x / max(float(rot_ext[0]), 1e-6),
        max_y / max(float(rot_ext[1]), 1e-6),
        max_z / max(float(rot_ext[2]), 1e-6),
    )
    if fit_scale < 1.0:
        mesh.apply_scale(fit_scale)

    # Position inside wind tunnel
    cx = float(np.clip(center_x_ratio, 0.18, 0.55)) * nx
    cy = float(np.clip(center_y_ratio, 0.25, 0.75)) * ny
    cz = float(np.clip(center_z_ratio, 0.25, 0.75)) * nz
    mesh.apply_translation([cx, cy, cz])

    # Surface voxelization at pitch=1.0 cell, then solid interior fill
    vox = mesh.voxelized(pitch=1.0)
    pts = vox.points  # world-space voxel centers
    mask = np.zeros((nx, ny, nz), dtype=np.uint8)
    if len(pts) > 0:
        idx = np.floor(pts).astype(np.int32)
        valid = (
            (idx[:, 0] >= MARGIN_X_IN)
            & (idx[:, 0] < nx - MARGIN_X_OUT)
            & (idx[:, 1] >= MARGIN_YZ)
            & (idx[:, 1] < ny - MARGIN_YZ)
            & (idx[:, 2] >= MARGIN_YZ)
            & (idx[:, 2] < nz - MARGIN_YZ)
        )
        idx = idx[valid]
        mask[idx[:, 0], idx[:, 1], idx[:, 2]] = 1
        # Fill enclosed interior cavities so shell meshes become solid fluid barriers
        filled = ndimage.binary_fill_holes(mask > 0)
        mask = filled.astype(np.uint8)

    # Enforce margins strictly
    mask[:MARGIN_X_IN, :, :] = 0
    mask[nx - MARGIN_X_OUT :, :, :] = 0
    mask[:, :MARGIN_YZ, :] = 0
    mask[:, ny - MARGIN_YZ :, :] = 0
    mask[:, :, :MARGIN_YZ] = 0
    mask[:, :, nz - MARGIN_YZ :] = 0

    solid_cells = int(mask.sum())
    if solid_cells == 0:
        raise ValueError("Voxelization produced an empty obstacle; try a larger size or grid.")

    frontal_area = float(mask.any(axis=0).sum())
    # Characteristic streamwise length from occupied X span
    occ_x = np.where(mask.any(axis=(1, 2)))[0]
    char_length = max(6.0, float(occ_x[-1] - occ_x[0] + 1)) if len(occ_x) > 0 else 12.0

    return VoxelGeometry3D(
        mask=np.ascontiguousarray(mask, dtype=np.uint8),
        char_length=char_length,
        ref_area=max(1.0, frontal_area),
        frontal_area=frontal_area,
        solid_cells=solid_cells,
    )


def extract_obstacle_surface_mesh(mask_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build a crisp exposed-face triangle mesh from a ``(nx, ny, nz)`` uint8 voxel mask.

    Vertices are centered around ``(nx/2, ny/2, nz/2)`` in physics coordinates ``(X, Y, Z)``
    with counter-clockwise outward winding for Three.js ``BufferGeometry``.
    Returns ``(positions, normals)`` as contiguous float32 arrays of shape ``(n_verts, 3)``.
    """
    solid = np.asarray(mask_3d, dtype=np.uint8) > 0
    nx, ny, nz = solid.shape
    if not solid.any():
        empty = np.zeros((0, 3), dtype=np.float32)
        return empty, empty

    padded = np.pad(solid, 1, mode="constant", constant_values=False)

    # 6 face directions: (exposed_mask, 4 CCW quad corners relative to (i,j,k), outward normal)
    face_defs = [
        (
            solid & (~padded[2:, 1:-1, 1:-1]),  # +X
            np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]], dtype=np.float32),
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
        ),
        (
            solid & (~padded[:-2, 1:-1, 1:-1]),  # -X
            np.array([[0, 0, 1], [0, 1, 1], [0, 1, 0], [0, 0, 0]], dtype=np.float32),
            np.array([-1.0, 0.0, 0.0], dtype=np.float32),
        ),
        (
            solid & (~padded[1:-1, 2:, 1:-1]),  # +Y
            np.array([[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]], dtype=np.float32),
            np.array([0.0, 1.0, 0.0], dtype=np.float32),
        ),
        (
            solid & (~padded[1:-1, :-2, 1:-1]),  # -Y
            np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0], [1, 0, 1]], dtype=np.float32),
            np.array([0.0, -1.0, 0.0], dtype=np.float32),
        ),
        (
            solid & (~padded[1:-1, 1:-1, 2:]),  # +Z
            np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.float32),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        ),
        (
            solid & (~padded[1:-1, 1:-1, :-2]),  # -Z
            np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32),
            np.array([0.0, 0.0, -1.0], dtype=np.float32),
        ),
    ]

    tri_idx = np.array([0, 1, 2, 0, 2, 3], dtype=np.int32)
    origin_shift = np.array([0.5 * nx, 0.5 * ny, 0.5 * nz], dtype=np.float32)

    pos_chunks: list[np.ndarray] = []
    norm_chunks: list[np.ndarray] = []

    for exp_mask, quad_corners, normal in face_defs:
        coords = np.argwhere(exp_mask).astype(np.float32)  # (M, 3)
        if len(coords) == 0:
            continue
        # (M, 6, 3) triangle vertices
        tri_verts = coords[:, None, :] + quad_corners[tri_idx][None, :, :] - origin_shift[None, None, :]
        n_verts = len(coords) * 6
        pos_chunks.append(tri_verts.reshape(n_verts, 3))
        norm_chunks.append(np.broadcast_to(normal, (n_verts, 3)).copy())

    if not pos_chunks:
        empty = np.zeros((0, 3), dtype=np.float32)
        return empty, empty

    positions = np.ascontiguousarray(np.concatenate(pos_chunks, axis=0), dtype="<f4")
    normals = np.ascontiguousarray(np.concatenate(norm_chunks, axis=0), dtype="<f4")
    return positions, normals
