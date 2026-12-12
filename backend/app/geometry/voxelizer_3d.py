"""3D mesh import (.stl / .obj), voxelization, smooth CAD display meshes, and voxel fallback.

Provides:
- ``voxelize_mesh_bytes``: loads binary/ASCII STL or OBJ meshes, scales/orients them into the
  wind tunnel, retains the smooth triangle display mesh, voxelizes + fills interior voids, and
  computes exact frontal area A_ref.
- ``build_preset_display_mesh_3d``: generates crisp smooth analytical CAD triangle meshes
  (sphere, lofted NACA wing with rounded tips, Ahmed body, revolved ogive rocket + 4 fins,
  cylinder, box) matching ``shapes_3d.py`` voxel geometry to sub-voxel precision.
- ``trimesh_to_display_arrays``: splits sharp creases (>35°) and exports flat float32
  ``(positions, normals)`` ready for Three.js ``BufferGeometry`` and GPU surface Cp probing.
- ``extract_obstacle_surface_mesh``: exposed-face voxel fallback mesh extractor.
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
from scipy import ndimage
import trimesh

from app.geometry.shapes_2d import generate_naca4_polygon
from app.geometry.shapes_3d import (
    MARGIN_X_IN,
    MARGIN_X_OUT,
    MARGIN_YZ,
    Preset3DConfig,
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


def trimesh_to_display_arrays(
    mesh: trimesh.Trimesh,
    nx: int,
    ny: int,
    nz: int,
    *,
    crease_deg: float = 38.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a tunnel-space ``Trimesh`` into centered ``(positions, normals)`` float32 arrays.

    Preserves smooth vertex normals on curved surfaces (spheres, airfoils, ogives) and crisp
    face normals on sharp architectural creases (wing tips, fins, box edges) via angle threshold.
    """
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        empty = np.zeros((0, 3), dtype="<f4")
        return empty, empty

    m = mesh.copy()
    # Fix any inverted winding silently so outward normals always point into fluid
    try:
        trimesh.repair.fix_normals(m)
    except Exception:
        pass

    verts = np.asarray(m.vertices, dtype=np.float32)
    faces = np.asarray(m.faces, dtype=np.int32)
    face_normals = np.asarray(m.face_normals, dtype=np.float32)
    vertex_normals = np.asarray(m.vertex_normals, dtype=np.float32)

    origin_shift = np.array([0.5 * nx, 0.5 * ny, 0.5 * nz], dtype=np.float32)
    tri_pos = verts[faces] - origin_shift[None, None, :]  # (F, 3, 3)

    # Blend smooth vertex normals vs flat face normals per corner based on crease angle
    cos_thresh = math.cos(math.radians(crease_deg))
    vn_corners = vertex_normals[faces]  # (F, 3, 3)
    fn_expanded = np.broadcast_to(face_normals[:, None, :], vn_corners.shape)
    dots = np.sum(vn_corners * fn_expanded, axis=2, keepdims=True)
    tri_norm = np.where(dots >= cos_thresh, vn_corners, fn_expanded)

    # Normalize safely
    norms = np.linalg.norm(tri_norm, axis=2, keepdims=True)
    tri_norm = np.where(norms > 1e-6, tri_norm / np.maximum(norms, 1e-6), fn_expanded)

    positions = np.ascontiguousarray(tri_pos.reshape(-1, 3), dtype="<f4")
    normals = np.ascontiguousarray(tri_norm.reshape(-1, 3), dtype="<f4")
    return positions, normals


def _build_lofted_wing_mesh(
    chord: float,
    half_span: float,
    naca_code: str,
) -> trimesh.Trimesh:
    """Construct a smooth lofted 3D finite NACA wing with rounded elliptic wingtips."""
    # Closed 2D NACA profile centered at quarter-chord (0, 0) in physics XY
    poly = generate_naca4_polygon(
        naca_code,
        chord=chord,
        center_x=0.0,
        center_y=0.0,
        aoa_deg=0.0,
        n_points=42,
    )
    # Remove duplicate closing point if present
    if np.allclose(poly[0], poly[-1], atol=1e-5):
        poly = poly[:-1]
    n_ring = len(poly)

    # Spanwise stations from -1 to +1 with denser clustering at rounded tips
    z_fracs = np.array(
        [-0.998, -0.985, -0.955, -0.92, -0.70, -0.35, 0.0, 0.35, 0.70, 0.92, 0.955, 0.985, 0.998],
        dtype=np.float64,
    )
    rings: list[np.ndarray] = []
    for zf in z_fracs:
        af = abs(zf)
        taper = (
            1.0
            if af <= 0.92
            else math.sqrt(max(0.02, 1.0 - ((af - 0.92) / 0.08) ** 2))
        )
        z_val = zf * half_span
        # Scale thickness slightly at tips while keeping camber line smooth
        ring = np.column_stack(
            [
                poly[:, 0],
                poly[:, 1] * taper,
                np.full(n_ring, z_val, dtype=np.float64),
            ]
        )
        rings.append(ring)

    verts_list = [r for r in rings]
    # Tip center cap vertices
    tip_left = np.array([[0.25 * chord, 0.0, -half_span]], dtype=np.float64)
    tip_right = np.array([[0.25 * chord, 0.0, +half_span]], dtype=np.float64)
    verts = np.vstack(verts_list + [tip_left, tip_right])
    idx_left_cap = len(verts) - 2
    idx_right_cap = len(verts) - 1

    faces: list[list[int]] = []
    n_stations = len(rings)
    for s in range(n_stations - 1):
        b0 = s * n_ring
        b1 = (s + 1) * n_ring
        for i in range(n_ring):
            ni = (i + 1) % n_ring
            faces.append([b0 + i, b0 + ni, b1 + ni])
            faces.append([b0 + i, b1 + ni, b1 + i])

    # Cap left (-Z) and right (+Z) wingtips
    b_last = (n_stations - 1) * n_ring
    for i in range(n_ring):
        ni = (i + 1) % n_ring
        faces.append([idx_left_cap, ni, i])
        faces.append([idx_right_cap, b_last + i, b_last + ni])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int32), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def _build_ahmed_body_mesh(length: float, height: float, width: float) -> trimesh.Trimesh:
    """Build a smooth Ahmed Body mesh with rounded front nose and 25° slanted backlight."""
    # Build smooth 2D side silhouette (x_local, y_local) with rounded front & 25° slant
    nose_r = 0.096 * length
    slant_x = 0.787 * length
    slant_slope = math.tan(math.radians(25.0))
    rear_y_top = 0.5 * height - slant_slope * (length - slant_x)

    pts_2d: list[tuple[float, float]] = []
    # Bottom flat -> front lower curve -> front upper curve -> roof -> slant -> rear base
    angles_bot = np.linspace(-math.pi * 0.5, 0.0, 9)
    for a in angles_bot:
        px = nose_r * (1.0 - math.cos(a))
        py = -0.5 * height + nose_r * (1.0 + math.sin(a))
        pts_2d.append((px, py))

    # Vertical/rounded front face up to top nose arc
    angles_top = np.linspace(0.0, math.pi * 0.5, 9)
    for a in angles_top:
        px = nose_r * (1.0 - math.cos(a))
        py = 0.5 * height - nose_r * (1.0 - math.sin(a))
        pts_2d.append((px, py))

    # Flat roof to slant start, then 25° slant, then vertical rear base
    pts_2d.append((slant_x, 0.5 * height))
    pts_2d.append((length, rear_y_top))
    pts_2d.append((length, -0.5 * height))

    # Shift x so xn = (lx / length) + 0.40 -> lx = x - 0.40 * length
    poly = np.array([(x - 0.40 * length, y) for (x, y) in pts_2d], dtype=np.float64)
    n_ring = len(poly)

    # Loft along Z with gentle rounded front-side shoulders
    z_fracs = np.array([-0.50, -0.46, -0.35, 0.0, 0.35, 0.46, 0.50], dtype=np.float64)
    rings: list[np.ndarray] = []
    for zf in z_fracs:
        af = abs(zf)
        # Subtle shoulder rounding near outer Z walls at the nose
        z_taper = 1.0 if af <= 0.44 else math.sqrt(max(0.70, 1.0 - ((af - 0.44) / 0.08) ** 2 * 0.3))
        z_val = zf * width
        ring = np.column_stack(
            [
                poly[:, 0],
                poly[:, 1] * z_taper,
                np.full(n_ring, z_val, dtype=np.float64),
            ]
        )
        rings.append(ring)

    centroid_2d = poly.mean(axis=0)
    cap_l = np.array([[centroid_2d[0], centroid_2d[1], -0.5 * width]], dtype=np.float64)
    cap_r = np.array([[centroid_2d[0], centroid_2d[1], +0.5 * width]], dtype=np.float64)
    verts = np.vstack(rings + [cap_l, cap_r])
    idx_l = len(verts) - 2
    idx_r = len(verts) - 1

    faces: list[list[int]] = []
    for s in range(len(rings) - 1):
        b0 = s * n_ring
        b1 = (s + 1) * n_ring
        for i in range(n_ring):
            ni = (i + 1) % n_ring
            faces.append([b0 + i, b0 + ni, b1 + ni])
            faces.append([b0 + i, b1 + ni, b1 + i])
    b_last = (len(rings) - 1) * n_ring
    for i in range(n_ring):
        ni = (i + 1) % n_ring
        faces.append([idx_l, ni, i])
        faces.append([idx_r, b_last + i, b_last + ni])

    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int32), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def _build_rocket_mesh(length: float, body_r: float) -> trimesh.Trimesh:
    """Construct a smooth revolved ogive rocket fuselage plus 4 swept delta tail fins."""
    # Revolved axisymmetric profile along X: xn in [0, 1] -> lx = (xn - 0.42) * length
    x_samples = np.concatenate(
        [
            np.linspace(0.002, 0.30, 14),
            np.linspace(0.35, 0.92, 6),
            np.linspace(0.94, 1.00, 4),
        ]
    )
    r_samples = np.where(
        x_samples < 0.30,
        body_r * np.sqrt(np.clip(1.0 - ((0.30 - x_samples) / 0.30) ** 2, 0.0, 1.0)),
        np.where(
            x_samples <= 0.92,
            body_r,
            body_r * (1.0 - 0.25 * ((x_samples - 0.92) / 0.08)),
        ),
    )

    n_seg = 28
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    rings: list[np.ndarray] = []
    for xn, rv in zip(x_samples, r_samples):
        lx = (xn - 0.42) * length
        ring = np.column_stack([np.full(n_seg, lx), rv * cos_t, rv * sin_t])
        rings.append(ring)

    nose_pt = np.array([[-0.42 * length, 0.0, 0.0]])
    tail_pt = np.array([[0.58 * length, 0.0, 0.0]])
    verts = np.vstack(rings + [nose_pt, tail_pt])
    idx_nose = len(verts) - 2
    idx_tail = len(verts) - 1

    faces: list[list[int]] = []
    for s in range(len(rings) - 1):
        b0 = s * n_seg
        b1 = (s + 1) * n_seg
        for i in range(n_seg):
            ni = (i + 1) % n_seg
            faces.append([b0 + i, b1 + ni, b0 + ni])
            faces.append([b0 + i, b1 + i, b1 + ni])
    b_last = (len(rings) - 1) * n_seg
    for i in range(n_seg):
        ni = (i + 1) % n_seg
        faces.append([idx_nose, i, ni])
        faces.append([idx_tail, b_last + ni, b_last + i])

    fuselage = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int32), process=True)

    # 4 cruciform swept delta fins
    fin_x0 = (0.68 - 0.42) * length
    fin_x_mid = (0.88 - 0.42) * length
    fin_x1 = (0.98 - 0.42) * length
    fin_span = body_r * 2.35
    fin_thick = max(0.75, body_r * 0.28)

    fin_parts: list[trimesh.Trimesh] = [fuselage]
    for angle_deg in (0.0, 90.0, 180.0, 270.0):
        # Swept fin polygon in XY plane (root along fuselage, tip at +Y = fin_span)
        fp = np.array(
            [
                [fin_x0, body_r * 0.75],
                [fin_x_mid, fin_span],
                [fin_x1, fin_span],
                [fin_x1, body_r * 0.70],
            ],
            dtype=np.float64,
        )
        # Extrude symmetrically along Z by fin_thick
        v_front = np.column_stack([fp, np.full(4, +0.5 * fin_thick)])
        v_back = np.column_stack([fp, np.full(4, -0.5 * fin_thick)])
        f_verts = np.vstack([v_front, v_back])
        f_faces = np.array(
            [
                [0, 1, 2], [0, 2, 3],  # +Z
                [4, 6, 5], [4, 7, 6],  # -Z
                [0, 4, 5], [0, 5, 1],  # leading edge
                [1, 5, 6], [1, 6, 2],  # outer tip
                [2, 6, 7], [2, 7, 3],  # trailing edge
                [3, 7, 4], [3, 4, 0],  # root
            ],
            dtype=np.int32,
        )
        fin = trimesh.Trimesh(vertices=f_verts, faces=f_faces, process=True)
        if angle_deg != 0.0:
            fin.apply_transform(_rotation_matrix_euler(0.0, 0.0, angle_deg))
        fin_parts.append(fin)

    combined = trimesh.util.concatenate(fin_parts)
    trimesh.repair.fix_normals(combined)
    return combined


def build_preset_display_mesh_3d(
    nx: int,
    ny: int,
    nz: int,
    config: Preset3DConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a smooth CAD-grade display mesh ``(positions, normals)`` for built-in 3D presets."""
    if config.preset == "empty":
        empty = np.zeros((0, 3), dtype="<f4")
        return empty, empty

    base_dim = float(min(ny, nz))
    size_r = float(np.clip(config.size_ratio, 0.12, 0.55))
    span_r = float(np.clip(config.span_ratio, 0.20, 0.85))
    cx = float(np.clip(config.center_x_ratio, 0.18, 0.55)) * nx
    cy = float(np.clip(config.center_y_ratio, 0.25, 0.75)) * ny
    cz = float(np.clip(config.center_z_ratio, 0.25, 0.75)) * nz

    if config.preset == "sphere":
        radius = max(3.5, 0.5 * size_r * base_dim)
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=radius)
    elif config.preset == "wing":
        chord = max(12.0, min(nx * 0.42, size_r * nx * 1.05))
        half_span = max(6.0, 0.5 * span_r * nz)
        mesh = _build_lofted_wing_mesh(chord, half_span, config.naca_code)
    elif config.preset == "ahmed":
        length = max(18.0, min(nx * 0.44, size_r * nx * 1.25))
        height = length * 0.276
        width = length * 0.373
        clearance = max(2.0, 0.174 * height)
        cy = float(MARGIN_YZ) + clearance + 0.5 * height
        mesh = _build_ahmed_body_mesh(length, height, width)
    elif config.preset == "rocket":
        length = max(22.0, min(nx * 0.46, size_r * nx * 1.35))
        body_r = max(2.2, length * 0.115)
        mesh = _build_rocket_mesh(length, body_r)
    elif config.preset == "cylinder":
        radius = max(3.5, 0.45 * size_r * base_dim)
        half_span = max(6.0, 0.5 * span_r * nz)
        mesh = trimesh.creation.cylinder(radius=radius, height=2.0 * half_span, sections=44)
    else:
        half_side = max(3.5, 0.45 * size_r * base_dim)
        mesh = trimesh.creation.box(
            extents=[2.0 * half_side, 2.0 * half_side, 2.0 * half_side * 1.15]
        )

    if abs(config.pitch_deg) > 1e-6 or abs(config.yaw_deg) > 1e-6 or abs(config.roll_deg) > 1e-6:
        mesh.apply_transform(
            _rotation_matrix_euler(config.pitch_deg, config.yaw_deg, config.roll_deg)
        )

    mesh.apply_translation([cx, cy, cz])
    return trimesh_to_display_arrays(mesh, nx, ny, nz)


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
    """Load an STL/OBJ mesh from bytes, retain its smooth display mesh, and voxelize into ``(nx, ny, nz)``."""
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
    bounds = mesh.bounds
    extents = bounds[1] - bounds[0]
    max_extent = float(np.max(extents))
    if not math.isfinite(max_extent) or max_extent <= 1e-9:
        raise ValueError("Uploaded 3D mesh has zero bounding-box extent.")

    mesh.apply_translation(-0.5 * (bounds[0] + bounds[1]))

    size_r = float(np.clip(size_ratio, 0.14, 0.55))
    target_extent = min(float(nx) * 0.44, float(min(ny, nz)) * (size_r * 2.2))
    target_extent = max(8.0, target_extent)
    mesh.apply_scale(target_extent / max_extent)

    if abs(pitch_deg) > 1e-6 or abs(yaw_deg) > 1e-6 or abs(roll_deg) > 1e-6:
        mesh.apply_transform(_rotation_matrix_euler(pitch_deg, yaw_deg, roll_deg))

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

    cx = float(np.clip(center_x_ratio, 0.18, 0.55)) * nx
    cy = float(np.clip(center_y_ratio, 0.25, 0.75)) * ny
    cz = float(np.clip(center_z_ratio, 0.25, 0.75)) * nz
    mesh.apply_translation([cx, cy, cz])

    # Retain the exact smooth transformed triangle mesh for Three.js + GPU surface Cp
    disp_pos, disp_norm = trimesh_to_display_arrays(mesh, nx, ny, nz)

    # Surface voxelization at pitch=1.0 cell, then solid interior fill
    vox = mesh.voxelized(pitch=1.0)
    pts = vox.points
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
        filled = ndimage.binary_fill_holes(mask > 0)
        mask = filled.astype(np.uint8)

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
    occ_x = np.where(mask.any(axis=(1, 2)))[0]
    char_length = max(6.0, float(occ_x[-1] - occ_x[0] + 1)) if len(occ_x) > 0 else 12.0

    return VoxelGeometry3D(
        mask=np.ascontiguousarray(mask, dtype=np.uint8),
        char_length=char_length,
        ref_area=max(1.0, frontal_area),
        frontal_area=frontal_area,
        solid_cells=solid_cells,
        display_positions=disp_pos,
        display_normals=disp_norm,
    )


def extract_obstacle_surface_mesh(mask_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build an exposed-face triangle mesh from a ``(nx, ny, nz)`` uint8 voxel mask."""
    solid = np.asarray(mask_3d, dtype=np.uint8) > 0
    nx, ny, nz = solid.shape
    if not solid.any():
        empty = np.zeros((0, 3), dtype="<f4")
        return empty, empty

    padded = np.pad(solid, 1, mode="constant", constant_values=False)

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
        coords = np.argwhere(exp_mask).astype(np.float32)
        if len(coords) == 0:
            continue
        tri_verts = (
            coords[:, None, :]
            + quad_corners[tri_idx][None, :, :]
            - origin_shift[None, None, :]
        )
        n_verts = len(coords) * 6
        pos_chunks.append(tri_verts.reshape(n_verts, 3))
        norm_chunks.append(np.broadcast_to(normal, (n_verts, 3)).copy())

    if not pos_chunks:
        empty = np.zeros((0, 3), dtype="<f4")
        return empty, empty

    positions = np.ascontiguousarray(np.concatenate(pos_chunks, axis=0), dtype="<f4")
    normals = np.ascontiguousarray(np.concatenate(norm_chunks, axis=0), dtype="<f4")
    return positions, normals
