"""2D obstacle presets (cylinder, NACA 4-digit airfoils, square, wedge) and brush rasterization.

Coordinate convention:
- Physics coordinates: x in [0, width), y in [0, height) where +y points UP.
- Output masks: C-contiguous uint8 arrays of shape (height, width) where
  row 0 corresponds to top of viewport (y = height - 1) and row (height - 1)
  corresponds to bottom (y = 0). Values: 0 = fluid, 1 = solid.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Keep thin clearance margins from inlet (left), outlet (right), and top/bottom walls
MARGIN_LEFT = 4
MARGIN_RIGHT = 4
MARGIN_Y = 2


@dataclass(frozen=True)
class PresetConfig:
    """Parameters defining a built-in 2D wind-tunnel obstacle preset."""

    preset: str = "cylinder"
    naca_code: str = "2412"
    aoa_deg: float = 0.0
    size_ratio: float = 0.22
    center_x_ratio: float = 0.28
    center_y_ratio: float = 0.50


def parse_naca4_code(code: str) -> tuple[float, float, float, str]:
    """Parse a 4-digit NACA airfoil code (e.g. '2412', '0012') into (m, p, t, clean_code)."""
    digits = "".join(ch for ch in str(code) if ch.isdigit())
    if len(digits) != 4:
        digits = "0012"
    m = int(digits[0]) / 100.0
    p = int(digits[1]) / 10.0
    t = max(4, min(35, int(digits[2:4]))) / 100.0
    clean = f"{digits[0]}{digits[1]}{int(round(t * 100)):02d}"
    return m, p, t, clean


def generate_naca4_polygon(
    code: str = "2412",
    *,
    chord: float = 80.0,
    center_x: float = 110.0,
    center_y: float = 96.0,
    aoa_deg: float = 0.0,
    n_points: int = 100,
) -> np.ndarray:
    """Generate a closed 2D polygon (N, 2) in physics coordinates for a NACA 4-digit airfoil.

    Rotates around the quarter-chord point (0.25 * chord) so positive ``aoa_deg``
    pitches the leading edge UP and the trailing edge DOWN in a left-to-right flow.
    """
    m, p, t, _ = parse_naca4_code(code)

    # Cosine spacing clusters points smoothly near leading and trailing edges
    beta = np.linspace(0.0, math.pi, max(24, n_points), dtype=np.float64)
    x = 0.5 * (1.0 - np.cos(beta))

    # Closed trailing-edge thickness formula (-0.1036 x^4)
    yt = 5.0 * t * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * (x**2)
        + 0.2843 * (x**3)
        - 0.1036 * (x**4)
    )

    if m > 0.0 and 0.0 < p < 1.0:
        yc = np.where(
            x < p,
            (m / (p**2)) * (2.0 * p * x - x**2),
            (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
        )
        dyc_dx = np.where(
            x < p,
            (2.0 * m / (p**2)) * (p - x),
            (2.0 * m / ((1.0 - p) ** 2)) * (p - x),
        )
        theta = np.arctan(dyc_dx)
    else:
        yc = np.zeros_like(x)
        theta = np.zeros_like(x)

    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    # Assemble closed loop: trailing edge -> upper -> leading edge -> lower -> trailing edge
    px = np.concatenate([xu[::-1], xl[1:]])
    py = np.concatenate([yu[::-1], yl[1:]])

    # Scale by chord and shift pivot to quarter-chord (0.25 c)
    px = (px - 0.25) * chord
    py = py * chord

    # Rotate clockwise by AoA in right-handed (x right, y up): nose goes UP, tail goes DOWN
    rad = math.radians(-aoa_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    rx = px * cos_a - py * sin_a + center_x
    ry = px * sin_a + py * cos_a + center_y

    return np.column_stack([rx, ry])


def rasterize_polygon(width: int, height: int, vertices: np.ndarray) -> np.ndarray:
    """Vectorized even-odd point-in-polygon rasterizer returning a display-oriented uint8 mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if vertices.shape[0] < 3:
        return mask

    vx = vertices[:, 0]
    vy = vertices[:, 1]

    min_col = max(MARGIN_LEFT, int(math.floor(float(vx.min()))) - 1)
    max_col = min(width - 1 - MARGIN_RIGHT, int(math.ceil(float(vx.max()))) + 1)
    min_y = max(MARGIN_Y, int(math.floor(float(vy.min()))) - 1)
    max_y = min(height - 1 - MARGIN_Y, int(math.ceil(float(vy.max()))) + 1)

    if min_col > max_col or min_y > max_y:
        return mask

    cols = np.arange(min_col, max_col + 1, dtype=np.float64) + 0.5
    ys = np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5
    gx, gy = np.meshgrid(cols, ys)  # shape (ny_box, nx_box)

    inside = np.zeros(gx.shape, dtype=bool)
    n = len(vx)
    j = n - 1
    for i in range(n):
        xi, yi = vx[i], vy[i]
        xj, yj = vx[j], vy[j]
        cond = (yi > gy) != (yj > gy)
        if np.any(cond):
            x_intersect = (xj - xi) * (gy - yi) / (yj - yi + 1e-15) + xi
            inside ^= cond & (gx < x_intersect)
        j = i

    # Map physics y -> display row = height - 1 - y
    rows = (height - 1) - np.arange(min_y, max_y + 1)
    mask[np.ix_(rows, np.arange(min_col, max_col + 1))] = inside.astype(np.uint8)
    return mask


def _rotate_vertices(
    verts: np.ndarray,
    *,
    center_x: float,
    center_y: float,
    aoa_deg: float,
) -> np.ndarray:
    rad = math.radians(-aoa_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    rx = verts[:, 0] * cos_a - verts[:, 1] * sin_a + center_x
    ry = verts[:, 0] * sin_a + verts[:, 1] * cos_a + center_y
    return np.column_stack([rx, ry])


def build_preset_mask(width: int, height: int, config: PresetConfig) -> tuple[np.ndarray, float]:
    """Generate an obstacle mask and its characteristic length (in lattice cells).

    Returns ``(mask_u8, char_length_cells)``.
    """
    preset = config.preset.strip().lower()
    cx = float(np.clip(config.center_x_ratio, 0.12, 0.75)) * width
    cy = float(np.clip(config.center_y_ratio, 0.15, 0.85)) * height
    size_ratio = float(np.clip(config.size_ratio, 0.06, 0.45))

    if preset == "empty":
        return np.zeros((height, width), dtype=np.uint8), max(12.0, 0.15 * height)

    if preset == "cylinder":
        diameter = max(8.0, size_ratio * height)
        radius = 0.5 * diameter
        rows = np.arange(height, dtype=np.float64)
        cols = np.arange(width, dtype=np.float64)
        x = cols[None, :] + 0.5
        y = (height - 1 - rows)[:, None] + 0.5
        mask = (((x - cx) ** 2 + (y - cy) ** 2) <= radius**2).astype(np.uint8)
        _enforce_boundary_margins(mask)
        return mask, diameter

    if preset == "naca":
        # Airfoil chord scales nicely relative to tunnel width (default ~0.26 * width)
        chord = max(24.0, size_ratio * width * 0.95)
        verts = generate_naca4_polygon(
            code=config.naca_code,
            chord=chord,
            center_x=cx,
            center_y=cy,
            aoa_deg=config.aoa_deg,
            n_points=100,
        )
        mask = rasterize_polygon(width, height, verts)
        return mask, chord

    if preset == "square":
        side = max(8.0, size_ratio * height)
        half = 0.5 * side
        local = np.array(
            [[-half, -half], [half, -half], [half, half], [-half, half]],
            dtype=np.float64,
        )
        verts = _rotate_vertices(local, center_x=cx, center_y=cy, aoa_deg=config.aoa_deg)
        mask = rasterize_polygon(width, height, verts)
        return mask, side

    if preset == "wedge":
        base_h = max(10.0, size_ratio * height)
        length = base_h * 1.45
        local = np.array(
            [
                [-0.55 * length, 0.0],
                [0.45 * length, -0.5 * base_h],
                [0.45 * length, 0.5 * base_h],
            ],
            dtype=np.float64,
        )
        verts = _rotate_vertices(local, center_x=cx, center_y=cy, aoa_deg=config.aoa_deg)
        mask = rasterize_polygon(width, height, verts)
        return mask, base_h

    # Default fallback to cylinder
    return build_preset_mask(
        width,
        height,
        PresetConfig(
            preset="cylinder",
            aoa_deg=config.aoa_deg,
            size_ratio=config.size_ratio,
            center_x_ratio=config.center_x_ratio,
            center_y_ratio=config.center_y_ratio,
        ),
    )


def _enforce_boundary_margins(mask: np.ndarray) -> None:
    """Keep inlet, outlet, and top/bottom boundary cells strictly fluid."""
    mask[:, :MARGIN_LEFT] = 0
    mask[:, -MARGIN_RIGHT:] = 0
    mask[:MARGIN_Y, :] = 0
    mask[-MARGIN_Y:, :] = 0


def apply_brush_stroke(
    mask: np.ndarray,
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radius: float,
    erase: bool = False,
) -> np.ndarray:
    """Paint or erase a smooth capsule stroke on a display-oriented (height, width) uint8 mask.

    Coordinates ``(x0, y0)``, ``(x1, y1)`` are in display pixel coordinates:
    ``x in [0, width-1]`` left->right, ``y in [0, height-1]`` top->bottom.
    """
    height, width = mask.shape
    r = max(1.0, min(float(radius), min(width, height) * 0.25))

    min_c = max(MARGIN_LEFT, int(math.floor(min(x0, x1) - r)))
    max_c = min(width - 1 - MARGIN_RIGHT, int(math.ceil(max(x0, x1) + r)))
    min_r = max(MARGIN_Y, int(math.floor(min(y0, y1) - r)))
    max_r = min(height - 1 - MARGIN_Y, int(math.ceil(max(y0, y1) + r)))

    if min_c > max_c or min_r > max_r:
        return mask

    cols = np.arange(min_c, max_c + 1, dtype=np.float32)
    rows = np.arange(min_r, max_r + 1, dtype=np.float32)
    gx, gy = np.meshgrid(cols, rows)

    dx = float(x1 - x0)
    dy = float(y1 - y0)
    seg_len2 = dx * dx + dy * dy
    if seg_len2 < 1e-6:
        dist2 = (gx - x0) ** 2 + (gy - y0) ** 2
    else:
        t = np.clip(((gx - x0) * dx + (gy - y0) * dy) / seg_len2, 0.0, 1.0)
        proj_x = x0 + t * dx
        proj_y = y0 + t * dy
        dist2 = (gx - proj_x) ** 2 + (gy - proj_y) ** 2

    hit = dist2 <= (r * r)
    patch = mask[min_r : max_r + 1, min_c : max_c + 1]
    patch[hit] = 0 if erase else 1
    return mask
