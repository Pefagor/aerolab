"""3D wind-tunnel obstacle presets (sphere, finite NACA wing, Ahmed body, box, cylinder).

Coordinate convention (right-handed Cartesian physics grid):
- ``i in [0, nx)``: streamwise ``+X`` (inlet at ``i = 0``, outlet at ``i = nx - 1``)
- ``j in [0, ny)``: vertical ``+Y`` (bottom at ``j = 0``, top at ``j = ny - 1``)
- ``k in [0, nz)``: spanwise ``+Z`` (back at ``k = 0``, front at ``k = nz - 1``)

Voxel masks have shape ``(nx, ny, nz)`` with dtype ``uint8`` (``0 = fluid``, ``1 = solid``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.geometry.shapes_2d import parse_naca4_code

MARGIN_X_IN = 6
MARGIN_X_OUT = 6
MARGIN_YZ = 2


@dataclass(frozen=True)
class Preset3DConfig:
    """Parameters defining a built-in 3D wind-tunnel obstacle preset."""

    preset: str = "sphere"  # sphere | wing | ahmed | rocket | box | cylinder | empty
    naca_code: str = "2412"
    pitch_deg: float = 8.0  # angle of attack (rotation around Z)
    yaw_deg: float = 0.0  # sideslip angle (rotation around Y)
    roll_deg: float = 0.0  # bank angle (rotation around X)
    size_ratio: float = 0.30  # characteristic size relative to min(ny, nz)
    span_ratio: float = 0.62  # finite wing / cylinder span relative to nz
    center_x_ratio: float = 0.28
    center_y_ratio: float = 0.50
    center_z_ratio: float = 0.50


@dataclass(frozen=True)
class VoxelGeometry3D:
    """Rasterized 3D solid mask plus geometric reference metrics and smooth CAD mesh."""

    mask: np.ndarray  # shape (nx, ny, nz), uint8 (0/1)
    char_length: float  # characteristic length L_ref [cells] (diameter or chord)
    ref_area: float  # reference area A_ref [cells^2] (frontal or wing planform)
    frontal_area: float  # exact YZ projected frontal area [cells^2]
    solid_cells: int
    display_positions: np.ndarray | None = None  # centered float32 (N, 3)
    display_normals: np.ndarray | None = None  # unit float32 (N, 3)


def _apply_inverse_pitch_yaw(
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform grid offsets (dx, dy, dz) into body-local coordinates.

    Positive ``pitch_deg`` raises the leading edge (+Y at -X) in a +X flow (standard AoA).
    Positive ``yaw_deg`` turns the nose toward +Z.
    Positive ``roll_deg`` banks the right (+Z) wingtip downward (-Y).
    """
    # Inverse yaw around Y
    if abs(yaw_deg) > 1e-6:
        ry = math.radians(-yaw_deg)
        cy, sy = math.cos(ry), math.sin(ry)
        x1 = cy * dx + sy * dz
        z1 = -sy * dx + cy * dz
    else:
        x1, z1 = dx, dz

    # Inverse pitch around Z (nose up for +pitch)
    if abs(pitch_deg) > 1e-6:
        rp = math.radians(pitch_deg)
        cp, sp = math.cos(rp), math.sin(rp)
        x2 = cp * x1 - sp * dy
        y2 = sp * x1 + cp * dy
    else:
        x2, y2 = x1, dy

    # Inverse roll around X
    if abs(roll_deg) > 1e-6:
        rr = math.radians(-roll_deg)
        cr, sr = math.cos(rr), math.sin(rr)
        ly = cr * y2 - sr * z1
        lz = sr * y2 + cr * z1
        return x2, ly, lz

    return x2, y2, z1


def _naca4_half_thickness_and_camber(
    s: np.ndarray,
    code: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate closed NACA 4-digit half-thickness yt(s), camber yc(s), and cos(theta) for s in [0, 1]."""
    m, p, t, _ = parse_naca4_code(code)
    sc = np.clip(s, 0.0, 1.0)
    yt = 5.0 * t * (
        0.2969 * np.sqrt(sc)
        - 0.1260 * sc
        - 0.3516 * (sc**2)
        + 0.2843 * (sc**3)
        - 0.1036 * (sc**4)
    )
    if m > 0.0 and 0.0 < p < 1.0:
        yc = np.where(
            sc < p,
            (m / (p**2)) * (2.0 * p * sc - sc**2),
            (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * sc - sc**2),
        )
        dyc = np.where(
            sc < p,
            (2.0 * m / (p**2)) * (p - sc),
            (2.0 * m / ((1.0 - p) ** 2)) * (p - sc),
        )
        cos_theta = 1.0 / np.sqrt(1.0 + dyc * dyc)
    else:
        yc = np.zeros_like(sc)
        cos_theta = np.ones_like(sc)
    return yt, yc, cos_theta


def build_preset_mask_3d(
    nx: int,
    ny: int,
    nz: int,
    config: Preset3DConfig,
) -> VoxelGeometry3D:
    """Build a 3D obstacle mask ``(nx, ny, nz)`` and compute reference length and area."""
    nx = int(nx)
    ny = int(ny)
    nz = int(nz)
    mask = np.zeros((nx, ny, nz), dtype=np.uint8)

    base_dim = float(min(ny, nz))
    size_r = float(np.clip(config.size_ratio, 0.12, 0.55))
    span_r = float(np.clip(config.span_ratio, 0.20, 0.85))
    cx = float(np.clip(config.center_x_ratio, 0.18, 0.55)) * nx
    cy = float(np.clip(config.center_y_ratio, 0.25, 0.75)) * ny
    cz = float(np.clip(config.center_z_ratio, 0.25, 0.75)) * nz

    if config.preset == "empty":
        return VoxelGeometry3D(
            mask=mask,
            char_length=max(8.0, size_r * base_dim),
            ref_area=max(32.0, math.pi * (0.5 * size_r * base_dim) ** 2),
            frontal_area=0.0,
            solid_cells=0,
        )

    xs = (np.arange(nx, dtype=np.float32) + 0.5)[:, None, None] - cx
    ys = (np.arange(ny, dtype=np.float32) + 0.5)[None, :, None] - cy
    zs = (np.arange(nz, dtype=np.float32) + 0.5)[None, None, :] - cz

    char_length = max(6.0, size_r * base_dim)
    use_planform_ref = False
    planform_area = 0.0

    if config.preset == "sphere":
        radius = max(3.5, 0.5 * size_r * base_dim)
        char_length = 2.0 * radius
        solid = (xs * xs + ys * ys + zs * zs) <= (radius * radius)
        mask[solid] = 1

    elif config.preset == "wing":
        # Finite 3D wing with NACA 4-digit cross-section and rounded tips
        chord = max(12.0, min(nx * 0.42, size_r * nx * 1.05))
        half_span = max(6.0, 0.5 * span_r * nz)
        char_length = chord
        use_planform_ref = True
        planform_area = chord * (2.0 * half_span)

        lx, ly, lz = _apply_inverse_pitch_yaw(
            xs,
            ys,
            zs,
            pitch_deg=config.pitch_deg,
            yaw_deg=config.yaw_deg,
            roll_deg=config.roll_deg,
        )
        # Pivot at quarter-chord (0.25 * c)
        s = (lx / chord) + 0.25
        yt, yc, cos_th = _naca4_half_thickness_and_camber(s, config.naca_code)

        # Gentle elliptic tip rounding over outer 8% of span for realistic tip vortices
        span_frac = np.abs(lz) / max(half_span, 1.0)
        tip_taper = np.where(
            span_frac <= 0.92,
            1.0,
            np.sqrt(np.clip(1.0 - ((span_frac - 0.92) / 0.08) ** 2, 0.0, 1.0)),
        )
        # Taper minimum thickness near TE so Kutta trailing edge stays crisp (not a 1.3-cell blunt slab)
        min_te_half = np.maximum(0.28, 0.55 * (1.0 - 0.55 * np.clip(s, 0.0, 1.0)))
        half_thick = np.maximum(min_te_half, (yt * chord * tip_taper) / np.maximum(cos_th, 0.7))
        in_chord = (s >= 0.0) & (s <= 1.0)
        in_span = span_frac <= 1.0
        in_profile = np.abs(ly - yc * chord) <= half_thick
        mask[in_chord & in_span & in_profile] = 1

    elif config.preset == "ahmed":
        # Classic automotive Ahmed Body positioned at realistic ground clearance (G/H = 0.174)
        length = max(18.0, min(nx * 0.44, size_r * nx * 1.25))
        height = length * 0.276
        width = length * 0.373
        char_length = length

        # Place bottom of car near tunnel floor (j = MARGIN_YZ + ground_clearance)
        clearance = max(2.0, 0.174 * height)
        cy_ahmed = float(MARGIN_YZ) + clearance + 0.5 * height
        ys_ahmed = (np.arange(ny, dtype=np.float32) + 0.5)[None, :, None] - cy_ahmed

        lx, ly, lz = _apply_inverse_pitch_yaw(
            xs,
            ys_ahmed,
            zs,
            pitch_deg=config.pitch_deg,
            yaw_deg=config.yaw_deg,
            roll_deg=config.roll_deg,
        )
        # Local coordinates: x_n in [0, 1] from front nose to tail
        xn = (lx / length) + 0.40
        yn = ly / max(height, 1.0)  # [-0.5, +0.5]
        zn = lz / max(width, 1.0)  # [-0.5, +0.5]

        in_x = (xn >= 0.0) & (xn <= 1.0)
        # 4-edge rounded front nose over xn in [0, 0.096]
        front_cap = np.where(
            xn < 0.096,
            np.sqrt(np.clip(1.0 - ((0.096 - xn) / 0.096) ** 2, 0.0, 1.0)),
            1.0,
        )
        in_z = np.abs(zn) <= (0.5 * front_cap)
        # Authentic 25° slanted rear backlight over xn in [0.787, 1.0]
        slant_slope = math.tan(math.radians(25.0)) * (length / max(height, 1.0))
        roof_y = np.where(
            xn > 0.787,
            0.5 - slant_slope * (xn - 0.787),
            0.5 * front_cap,
        )
        floor_y = np.where(xn < 0.096, -0.5 * front_cap, -0.5)
        in_body = in_x & in_z & (yn >= floor_y) & (yn <= roof_y)
        mask[in_body] = 1

    elif config.preset == "rocket":
        # Axisymmetric slender rocket: ogive nose cone, cylindrical fuselage, 4 swept tail fins
        length = max(22.0, min(nx * 0.46, size_r * nx * 1.35))
        body_r = max(2.2, length * 0.115)
        char_length = length

        lx, ly, lz = _apply_inverse_pitch_yaw(
            xs,
            ys,
            zs,
            pitch_deg=config.pitch_deg,
            yaw_deg=config.yaw_deg,
            roll_deg=config.roll_deg,
        )
        # xn in [0, 1] from nose tip (0) to tail nozzle (1)
        xn = (lx / length) + 0.42
        r_radial = np.sqrt(ly * ly + lz * lz)

        # Smooth parabolic-ogive nose over [0, 0.30], cylinder [0.30, 0.92], boat-tail [0.92, 1.0]
        r_profile = np.where(
            xn < 0.30,
            body_r * np.sqrt(np.clip(1.0 - ((0.30 - xn) / 0.30) ** 2, 0.0, 1.0)),
            np.where(
                xn <= 0.92,
                body_r,
                body_r * (1.0 - 0.25 * ((xn - 0.92) / 0.08)),
            ),
        )
        in_fuselage = (xn >= 0.0) & (xn <= 1.0) & (r_radial <= r_profile)

        # 4 cruciform swept delta fins over xn in [0.68, 0.98]
        fin_t = np.clip((xn - 0.68) / 0.30, 0.0, 1.0)
        fin_span = body_r * (1.0 + 1.35 * np.minimum(1.0, fin_t * 1.45))
        fin_half_thick = max(0.85, body_r * 0.22)
        in_fin_x = (xn >= 0.68) & (xn <= 0.98)
        fin_v = in_fin_x & (np.abs(lz) <= fin_half_thick) & (np.abs(ly) <= fin_span)
        fin_h = in_fin_x & (np.abs(ly) <= fin_half_thick) & (np.abs(lz) <= fin_span)
        mask[in_fuselage | fin_v | fin_h] = 1

    elif config.preset == "cylinder":
        # Vertical circular cylinder spanning along Z (or finite span)
        radius = max(3.5, 0.45 * size_r * base_dim)
        half_span = max(6.0, 0.5 * span_r * nz)
        char_length = 2.0 * radius
        lx, ly, lz = _apply_inverse_pitch_yaw(
            xs,
            ys,
            zs,
            pitch_deg=config.pitch_deg,
            yaw_deg=config.yaw_deg,
            roll_deg=config.roll_deg,
        )
        solid = ((lx * lx + ly * ly) <= (radius * radius)) & (np.abs(lz) <= half_span)
        mask[solid] = 1

    else:
        # "box": Bluff rectangular cube / prism
        half_side = max(3.5, 0.45 * size_r * base_dim)
        char_length = 2.0 * half_side
        lx, ly, lz = _apply_inverse_pitch_yaw(
            xs,
            ys,
            zs,
            pitch_deg=config.pitch_deg,
            yaw_deg=config.yaw_deg,
            roll_deg=config.roll_deg,
        )
        solid = (
            (np.abs(lx) <= half_side)
            & (np.abs(ly) <= half_side)
            & (np.abs(lz) <= half_side * 1.15)
        )
        mask[solid] = 1

    # Enforce safe clearance margins from boundaries
    mask[:MARGIN_X_IN, :, :] = 0
    mask[nx - MARGIN_X_OUT :, :, :] = 0
    mask[:, :MARGIN_YZ, :] = 0
    mask[:, ny - MARGIN_YZ :, :] = 0
    mask[:, :, :MARGIN_YZ] = 0
    mask[:, :, nz - MARGIN_YZ :] = 0

    solid_cells = int(mask.sum())
    # Exact frontal projected area in the YZ plane [cells^2]
    frontal_area = float(mask.any(axis=0).sum())
    if use_planform_ref and planform_area > 1.0:
        ref_area = planform_area
    else:
        ref_area = max(frontal_area, 1.0)

    return VoxelGeometry3D(
        mask=np.ascontiguousarray(mask, dtype=np.uint8),
        char_length=float(char_length),
        ref_area=float(ref_area),
        frontal_area=float(frontal_area),
        solid_cells=solid_cells,
    )


def extract_obstacle_slice_display(
    mask_3d: np.ndarray,
    axis: str,
    index: int,
) -> np.ndarray:
    """Extract a display-oriented 2D uint8 obstacle slice (row 0 = top) from ``(nx, ny, nz)``.

    Slice orientations:
    - ``"xy"`` (side view, fixed ``k = index``): shape ``(ny, nx)``, col = ``x``, row 0 = ``y = ny-1``
    - ``"xz"`` (top view, fixed ``j = index``): shape ``(nz, nx)``, col = ``x``, row 0 = ``z = nz-1``
    - ``"yz"`` (rear/front view, fixed ``i = index``): shape ``(ny, nz)``, col = ``z``, row 0 = ``y = ny-1``
    """
    nx, ny, nz = mask_3d.shape
    ax = axis.lower()
    if ax == "xz":
        j = int(np.clip(index, 0, ny - 1))
        # mask_3d[:, j, :] has shape (nx, nz) -> transpose (nz, nx) -> flipud so row 0 = nz-1
        return np.ascontiguousarray(np.flipud(mask_3d[:, j, :].T), dtype=np.uint8)
    if ax == "yz":
        i = int(np.clip(index, 0, nx - 1))
        # mask_3d[i, :, :] has shape (ny, nz) -> flipud so row 0 = ny-1
        return np.ascontiguousarray(np.flipud(mask_3d[i, :, :]), dtype=np.uint8)
    k = int(np.clip(index, 0, nz - 1))
    # mask_3d[:, :, k] has shape (nx, ny) -> transpose (ny, nx) -> flipud so row 0 = ny-1
    return np.ascontiguousarray(np.flipud(mask_3d[:, :, k].T), dtype=np.uint8)
