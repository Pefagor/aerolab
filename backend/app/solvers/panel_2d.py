"""2D Hess-Smith Source + Constant-Vortex Panel Method solver for airfoils & closed bodies.

Solves the exact potential-flow boundary integral system with Kutta condition in
float64 (NumPy LAPACK), producing surface Cp(x/c), Cl, Cm(c/4), and evaluates the
full 2D velocity, Cp, and streamline fields on Taichi GPU in < 1 ms.

NOTE: Do NOT add `from __future__ import annotations` to this file — Taichi
inspects live type objects in `@ti.kernel` annotations.
"""

import math
import time
from typing import Any

import numpy as np
import taichi as ti

from app.geometry.shapes_2d import (
    PresetConfig,
    generate_naca4_polygon,
    parse_naca4_code,
    rasterize_polygon,
)
from app.protocol import FIELD_IDS
from app.runtime import init_taichi
from app.solvers.base import BaseSolver, FieldData, FieldSpec


@ti.kernel
def _panel_eval_grid_kernel(
    px: ti.types.ndarray(dtype=ti.f32, ndim=1),
    py: ti.types.ndarray(dtype=ti.f32, ndim=1),
    cos_t: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sin_t: ti.types.ndarray(dtype=ti.f32, ndim=1),
    plen: ti.types.ndarray(dtype=ti.f32, ndim=1),
    q_src: ti.types.ndarray(dtype=ti.f32, ndim=1),
    gamma: ti.f32,
    n_panels: ti.i32,
    u_inf: ti.f32,
    obs_disp: ti.types.ndarray(dtype=ti.i32, ndim=2),
    ux_disp: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy_disp: ti.types.ndarray(dtype=ti.f32, ndim=2),
    cp_disp: ti.types.ndarray(dtype=ti.f32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
):
    """Evaluate potential velocity (ux, uy) and pressure coefficient Cp on GPU."""
    inv_4pi = 1.0 / (4.0 * 3.14159265359)
    inv_2pi = 1.0 / (2.0 * 3.14159265359)
    inv_u2 = 1.0 / ti.max(u_inf * u_inf, 1e-6)

    for row, col in ux_disp:
        if obs_disp[row, col] != 0:
            ux_disp[row, col] = 0.0
            uy_disp[row, col] = 0.0
            cp_disp[row, col] = 0.0
            continue

        x = ti.cast(col, ti.f32) + 0.5
        y = ti.cast(ny - 1 - row, ti.f32) + 0.5

        u = u_inf
        v = 0.0

        for j in range(n_panels):
            dx = x - px[j]
            dy = y - py[j]
            ct = cos_t[j]
            st = sin_t[j]
            L = plen[j]

            xi = dx * ct + dy * st
            eta = -dx * st + dy * ct

            # Small core regularization prevents grid-cell spikes right on panel vertices
            eps2 = 0.09
            r1_2 = xi * xi + eta * eta + eps2
            r2_2 = (xi - L) * (xi - L) + eta * eta + eps2

            ln_term = inv_4pi * ti.log(r1_2 / r2_2)
            beta = ti.atan2(eta * L, xi * (xi - L) + eta * eta + eps2)
            ang_term = inv_2pi * beta

            qj = q_src[j]
            u_loc = qj * ln_term + gamma * ang_term
            v_loc = qj * ang_term - gamma * ln_term

            u += u_loc * ct - v_loc * st
            v += u_loc * st + v_loc * ct

        ux_disp[row, col] = u
        uy_disp[row, col] = v
        speed2 = u * u + v * v
        cp = 1.0 - speed2 * inv_u2
        cp_disp[row, col] = ti.min(1.2, ti.max(-4.0, cp))


@ti.kernel
def _panel_quantize_kernel(
    src: ti.types.ndarray(dtype=ti.f32, ndim=2),
    dst_q: ti.types.ndarray(dtype=ti.i32, ndim=2),
    min_val: ti.f32,
    inv_span: ti.f32,
):
    for row, col in src:
        norm = (src[row, col] - min_val) * inv_span
        clamped = ti.min(1.0, ti.max(0.0, norm))
        dst_q[row, col] = ti.cast(clamped * 255.0 + 0.5, ti.i32)


def _subdivide_polygon_cw(verts_ccw: np.ndarray, target_panels: int) -> np.ndarray:
    """Subdivide a simple polygon into roughly ``target_panels`` clockwise panels."""
    # Ensure clockwise order (negative signed area)
    x = verts_ccw[:, 0]
    y = verts_ccw[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    pts = verts_ccw[::-1] if area2 > 0.0 else verts_ccw.copy()

    edges = np.roll(pts, -1, axis=0) - pts
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    perim = float(lengths.sum())
    if perim < 1e-6:
        return pts

    out: list[np.ndarray] = []
    for k in range(len(pts)):
        n_seg = max(2, int(round(target_panels * lengths[k] / perim)))
        t = np.linspace(0.0, 1.0, n_seg, endpoint=False)
        seg_pts = pts[k][None, :] + t[:, None] * edges[k][None, :]
        out.append(seg_pts)
    return np.vstack(out)


def _build_clockwise_panel_contour(
    width: int,
    height: int,
    cfg: PresetConfig,
    n_panels: int,
) -> tuple[np.ndarray, float, float, float, bool]:
    """Return clockwise panel nodes (N+1, 2), chord, pivot_x, pivot_y, is_airfoil."""
    preset = cfg.preset.strip().lower()
    cx = float(np.clip(cfg.center_x_ratio, 0.15, 0.72)) * width
    cy = float(np.clip(cfg.center_y_ratio, 0.20, 0.80)) * height
    size_ratio = float(np.clip(cfg.size_ratio, 0.08, 0.42))

    if preset == "cylinder":
        radius = 0.5 * max(10.0, size_ratio * height)
        # Clockwise starting at rear stagnation point (theta = 0 -> -2*pi)
        theta = np.linspace(0.0, -2.0 * math.pi, n_panels + 1)
        px = cx + radius * np.cos(theta)
        py = cy + radius * np.sin(theta)
        nodes = np.column_stack([px, py])
        nodes[-1] = nodes[0]
        return nodes, 2.0 * radius, cx, cy, False

    if preset == "square":
        half = 0.5 * max(10.0, size_ratio * height)
        rad = math.radians(-cfg.aoa_deg)
        c_a, s_a = math.cos(rad), math.sin(rad)
        base = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
        rot = np.column_stack(
            [base[:, 0] * c_a - base[:, 1] * s_a + cx, base[:, 0] * s_a + base[:, 1] * c_a + cy]
        )
        sub = _subdivide_polygon_cw(rot, n_panels)
        nodes = np.vstack([sub, sub[0:1]])
        return nodes, 2.0 * half, cx, cy, False

    if preset == "wedge":
        base_h = max(12.0, size_ratio * height)
        length = base_h * 1.45
        rad = math.radians(-cfg.aoa_deg)
        c_a, s_a = math.cos(rad), math.sin(rad)
        base = np.array(
            [[-0.55 * length, 0.0], [0.45 * length, -0.5 * base_h], [0.45 * length, 0.5 * base_h]]
        )
        rot = np.column_stack(
            [base[:, 0] * c_a - base[:, 1] * s_a + cx, base[:, 0] * s_a + base[:, 1] * c_a + cy]
        )
        sub = _subdivide_polygon_cw(rot, n_panels)
        nodes = np.vstack([sub, sub[0:1]])
        return nodes, length, cx, cy, False

    # Default & 'naca' / 'empty' -> NACA 4-digit airfoil
    chord = max(32.0, size_ratio * width * 0.95)
    n_side = max(24, n_panels // 2 + 1)
    # generate_naca4_polygon returns TE -> upper -> LE -> lower -> TE (CCW);
    # reversing produces TE -> lower -> LE -> upper -> TE (strictly clockwise).
    poly_ccw = generate_naca4_polygon(
        code=cfg.naca_code,
        chord=chord,
        center_x=cx,
        center_y=cy,
        aoa_deg=cfg.aoa_deg,
        n_points=n_side,
    )
    nodes = poly_ccw[::-1].copy()
    nodes[-1] = nodes[0]
    return nodes, chord, cx, cy, True


def solve_hess_smith_panels(
    nodes_cw: np.ndarray,
    *,
    u_inf: float = 1.0,
    chord: float = 1.0,
    pivot_x: float = 0.0,
    pivot_y: float = 0.0,
    aoa_deg: float = 0.0,
    is_airfoil: bool = True,
) -> dict[str, Any]:
    """Solve the 2D Hess-Smith constant-source + constant-vortex panel system in float64."""
    x = nodes_cw[:, 0].astype(np.float64)
    y = nodes_cw[:, 1].astype(np.float64)
    n = len(x) - 1

    dx = x[1:] - x[:-1]
    dy = y[1:] - y[:-1]
    L = np.hypot(dx, dy)
    L_safe = np.maximum(L, 1e-12)
    cos_t = dx / L_safe
    sin_t = dy / L_safe

    # Outward unit normal for clockwise contour: (-sin_t, cos_t)
    nx_p = -sin_t
    ny_p = cos_t

    # Collocation midpoints
    xc = 0.5 * (x[:-1] + x[1:])
    yc = 0.5 * (y[:-1] + y[1:])

    # Influence matrices: pair (i, j) = effect of panel j at collocation point i
    rx = xc[:, None] - x[:-1][None, :]
    ry = yc[:, None] - y[:-1][None, :]
    ct_j = cos_t[None, :]
    st_j = sin_t[None, :]
    L_j = L_safe[None, :]

    xi = rx * ct_j + ry * st_j
    eta = -rx * st_j + ry * ct_j

    r1_2 = xi * xi + eta * eta
    r2_2 = (xi - L_j) ** 2 + eta * eta

    with np.errstate(divide="ignore", invalid="ignore"):
        ln_mat = np.log(r1_2 / r2_2) / (4.0 * math.pi)
    beta_mat = np.arctan2(eta * L_j, xi * (xi - L_j) + eta * eta) / (2.0 * math.pi)

    # Exact self-induction limits (i == j, eta -> 0+)
    diag = np.arange(n)
    ln_mat[diag, diag] = 0.0
    beta_mat[diag, diag] = 0.5

    # Local velocities induced by unit source (q_j=1) and unit CW vortex (gamma=1)
    # Global velocities from panel j at collocation point i
    us_glob = ln_mat * ct_j - beta_mat * st_j
    vs_glob = ln_mat * st_j + beta_mat * ct_j

    uv_glob = beta_mat * ct_j + ln_mat * st_j
    vv_glob = beta_mat * st_j - ln_mat * ct_j

    # Project onto panel i normal and tangent vectors
    ct_i = cos_t[:, None]
    st_i = sin_t[:, None]
    nxi = nx_p[:, None]
    nyi = ny_p[:, None]

    An_s = us_glob * nxi + vs_glob * nyi
    An_v = (uv_glob * nxi + vv_glob * nyi).sum(axis=1)

    At_s = us_glob * ct_i + vs_glob * st_i
    At_v = (uv_glob * ct_i + vv_glob * st_i).sum(axis=1)

    # Assemble (N+1) x (N+1) linear system: N tangency + 1 Kutta condition
    A = np.zeros((n + 1, n + 1), dtype=np.float64)
    b = np.zeros(n + 1, dtype=np.float64)

    A[:n, :n] = An_s
    A[:n, n] = An_v
    b[:n] = -(u_inf * nx_p)

    if is_airfoil:
        # Exact Kutta condition at sharp trailing edge: Vt[0] + Vt[n-1] = 0
        A[n, :n] = At_s[0, :] + At_s[n - 1, :]
        A[n, n] = At_v[0] + At_v[n - 1]
        b[n] = -u_inf * (cos_t[0] + cos_t[n - 1])
    else:
        # Non-lifting closed bluff body (cylinder/square/wedge): zero net circulation
        A[n, n] = 1.0
        b[n] = 0.0

    sol = np.linalg.solve(A, b)
    q = sol[:n]
    gamma = float(sol[n])

    # Surface tangential velocity and pressure coefficient Cp
    vt = u_inf * cos_t + At_s @ q + At_v * gamma
    cp = 1.0 - (vt / max(u_inf, 1e-9)) ** 2

    # Kutta-Joukowski lift coefficient and surface-integrated lift/moment
    circulation = gamma * float(L.sum())
    cl_kj = (2.0 * circulation) / max(u_inf * chord, 1e-9)
    cl_press = -float(np.sum(cp * L * ny_p)) / max(chord, 1e-9)
    # Nose-up positive quarter-chord pitching moment
    cm_c4 = float(
        np.sum(cp * L * ((xc - pivot_x) * ny_p - (yc - pivot_y) * nx_p))
    ) / max(chord * chord, 1e-9)

    # Compute chordwise x/c in body frame for clean Cp(x/c) engineering chart
    rad = math.radians(aoa_deg)
    c_a, s_a = math.cos(rad), math.sin(rad)
    dx_p = xc - pivot_x
    dy_p = yc - pivot_y
    x_body = dx_p * c_a - dy_p * s_a
    # Pivot is at 0.25 chord for NACA airfoils, 0.5 for symmetric bodies
    xc_norm = (x_body / max(chord, 1e-9)) + (0.25 if is_airfoil else 0.5)
    xc_norm = np.clip(xc_norm, 0.0, 1.0)

    half = n // 2
    # Lower surface is panels [0 .. half-1] (TE -> LE), upper is [half .. n-1] (LE -> TE)
    lower_x = xc_norm[:half][::-1]
    lower_cp = cp[:half][::-1]
    upper_x = xc_norm[half:]
    upper_cp = cp[half:]

    # Downsample Cp curve cleanly to <= 36 points per surface for compact telemetry JSON
    def _sample_curve(xs: np.ndarray, ys: np.ndarray, max_pts: int = 36) -> list[list[float]]:
        if len(xs) > max_pts:
            idx = np.linspace(0, len(xs) - 1, max_pts).astype(int)
            xs = xs[idx]
            ys = ys[idx]
        return [[round(float(xv), 4), round(float(yv), 3)] for xv, yv in zip(xs, ys)]

    return {
        "px": x[:-1].astype(np.float32),
        "py": y[:-1].astype(np.float32),
        "cos_t": cos_t.astype(np.float32),
        "sin_t": sin_t.astype(np.float32),
        "plen": L_safe.astype(np.float32),
        "q": q.astype(np.float32),
        "gamma": gamma,
        "cl": cl_kj if is_airfoil else cl_press,
        "cl_pressure": cl_press,
        "cm_c4": cm_c4,
        "cp_min": float(cp.min()),
        "cp_max": float(cp.max()),
        "cp_upper": _sample_curve(upper_x, upper_cp),
        "cp_lower": _sample_curve(lower_x, lower_cp),
    }


class Panel2DSolver(BaseSolver):
    """2D Potential-Flow Vortex Panel Method solver (Hess-Smith + Kutta condition)."""

    name = "panel_2d"
    label = "2D Панельный метод (вихревой)"
    description = (
        "Бессеточный потенциальный расчёт методом вихревых панелей (Hess–Smith + условие Кутты): "
        "мгновенные Cp(x/c), коэффициент подъёмной силы Cl, момент Cm и идеальные линии тока."
    )
    dimension = 2
    supports_brush = False
    supports_presets = True
    is_steady = True
    default_substeps = 1

    supported_fields = (
        FieldSpec(
            name="streamlines",
            field_id=FIELD_IDS["streamlines"],
            label="Линии тока ψ",
            units="ψ",
            default_colormap="smoke",
            diverging=False,
        ),
        FieldSpec(
            name="pressure",
            field_id=FIELD_IDS["pressure"],
            label="Давление Cp",
            units="Cp",
            default_colormap="rdbu",
            diverging=True,
        ),
        FieldSpec(
            name="speed",
            field_id=FIELD_IDS["speed"],
            label="Скорость |V|/U∞",
            units="V/U∞",
            default_colormap="turbo",
            diverging=False,
        ),
    )

    def __init__(self, width: int = 384, height: int = 192) -> None:
        init_taichi()
        super().__init__(width=width, height=height)

        self._u_inlet: float = 1.0
        self._n_panels: int = 96
        self._streamline_count: int = 22

        self._preset_cfg = PresetConfig(
            preset="naca",
            naca_code="2412",
            aoa_deg=6.0,
            size_ratio=0.30,
            center_x_ratio=0.45,
            center_y_ratio=0.50,
        )
        self._char_length: float = 0.30 * width * 0.95
        self._solid_cells: int = 0
        self._last_solve_ms: float = 0.0
        self._solution: dict[str, Any] = {}

        # GPU evaluation buffers (display-oriented (height, width))
        self._obs_nd: Any = None
        self._ux_nd: Any = None
        self._uy_nd: Any = None
        self._cp_nd: Any = None
        self._work_f32_nd: Any = None
        self._out_q_nd: Any = None

        # Cached display numpy arrays updated immediately on solve
        self._obstacle_np: np.ndarray = np.zeros((height, width), dtype=np.uint8)
        self._ux_np: np.ndarray = np.ones((height, width), dtype=np.float32)
        self._uy_np: np.ndarray = np.zeros((height, width), dtype=np.float32)
        self._cp_np: np.ndarray = np.zeros((height, width), dtype=np.float32)
        self._stream_np: np.ndarray = np.zeros((height, width), dtype=np.float32)

        self._allocate_buffers(width, height)
        self._solve_and_evaluate()

    def _allocate_buffers(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        shape = (self.height, self.width)
        self._obs_nd = ti.ndarray(dtype=ti.i32, shape=shape)
        self._ux_nd = ti.ndarray(dtype=ti.f32, shape=shape)
        self._uy_nd = ti.ndarray(dtype=ti.f32, shape=shape)
        self._cp_nd = ti.ndarray(dtype=ti.f32, shape=shape)
        self._work_f32_nd = ti.ndarray(dtype=ti.f32, shape=shape)
        self._out_q_nd = ti.ndarray(dtype=ti.i32, shape=shape)

    def _solve_and_evaluate(self) -> float:
        t0 = time.perf_counter()

        # Panel method requires a closed analytic contour (treat 'empty' as NACA 2412)
        effective_cfg = self._preset_cfg
        if effective_cfg.preset == "empty":
            effective_cfg = PresetConfig(
                preset="naca",
                naca_code=effective_cfg.naca_code,
                aoa_deg=effective_cfg.aoa_deg,
                size_ratio=max(0.24, effective_cfg.size_ratio),
                center_x_ratio=0.45,
                center_y_ratio=0.50,
            )
            self._preset_cfg = effective_cfg

        nodes_cw, chord, piv_x, piv_y, is_airfoil = _build_clockwise_panel_contour(
            self.width, self.height, effective_cfg, self._n_panels
        )
        self._char_length = chord

        # Rasterize exact airfoil/body polygon into display mask
        mask = rasterize_polygon(self.width, self.height, nodes_cw[:-1])
        self._obstacle_np = mask
        self._solid_cells = int(mask.sum())
        self._obs_nd.from_numpy(mask.astype(np.int32))

        # Solve exact Hess-Smith panel linear system (float64)
        sol = solve_hess_smith_panels(
            nodes_cw,
            u_inf=self._u_inlet,
            chord=chord,
            pivot_x=piv_x,
            pivot_y=piv_y,
            aoa_deg=effective_cfg.aoa_deg,
            is_airfoil=is_airfoil,
        )
        self._solution = sol

        # Upload compact 1D panel arrays to GPU and evaluate whole 2D grid in parallel
        n_p = len(sol["px"])
        px_nd = ti.ndarray(dtype=ti.f32, shape=(n_p,))
        py_nd = ti.ndarray(dtype=ti.f32, shape=(n_p,))
        ct_nd = ti.ndarray(dtype=ti.f32, shape=(n_p,))
        st_nd = ti.ndarray(dtype=ti.f32, shape=(n_p,))
        pl_nd = ti.ndarray(dtype=ti.f32, shape=(n_p,))
        q_nd = ti.ndarray(dtype=ti.f32, shape=(n_p,))
        px_nd.from_numpy(sol["px"])
        py_nd.from_numpy(sol["py"])
        ct_nd.from_numpy(sol["cos_t"])
        st_nd.from_numpy(sol["sin_t"])
        pl_nd.from_numpy(sol["plen"])
        q_nd.from_numpy(sol["q"])

        _panel_eval_grid_kernel(
            px_nd,
            py_nd,
            ct_nd,
            st_nd,
            pl_nd,
            q_nd,
            float(sol["gamma"]),
            n_p,
            self._u_inlet,
            self._obs_nd,
            self._ux_nd,
            self._uy_nd,
            self._cp_nd,
            self.width,
            self.height,
        )
        ti.sync()

        self._ux_np = self._ux_nd.to_numpy()
        self._uy_np = self._uy_nd.to_numpy()
        self._cp_np = self._cp_nd.to_numpy()

        # Single-valued streamfunction psi via vertical integration from bottom (row = height - 1)
        # Since net source strength sum(q*L) == 0 for a closed body, psi is strictly single-valued.
        ux_bottom_up = self._ux_np[::-1, :]
        psi_bu = np.cumsum(ux_bottom_up, axis=0)
        psi = psi_bu[::-1, :]

        # Render crisp anti-aliased streamline bands from psi
        psi_span = max(float(self._u_inlet * self.height), 1e-6)
        phase = (psi / psi_span) * float(self._streamline_count)
        dist_to_line = np.abs(phase - np.round(phase))
        # Sharp crisp ribbon curves (1.0 on streamlines, subtle speed backdrop between them)
        line_intensity = np.exp(-((dist_to_line / 0.11) ** 2))
        speed_norm = np.clip(
            np.hypot(self._ux_np, self._uy_np) / max(self._u_inlet * 2.0, 1e-6), 0.0, 1.0
        )
        stream_vis = np.clip(0.14 * speed_norm + 0.86 * line_intensity, 0.0, 1.0)
        stream_vis[self._obstacle_np != 0] = 0.0
        self._stream_np = stream_vis.astype(np.float32)

        self.step_count += 1
        self._last_solve_ms = (time.perf_counter() - t0) * 1000.0
        return self._last_solve_ms

    def apply_preset(self, config: PresetConfig, *, reset_flow: bool = False) -> None:
        del reset_flow
        _, _, _, clean_code = parse_naca4_code(config.naca_code)
        # Center the airfoil nicely at 42% of tunnel width for symmetric potential streamlines
        self._preset_cfg = PresetConfig(
            preset=config.preset if config.preset != "empty" else "naca",
            naca_code=clean_code,
            aoa_deg=config.aoa_deg,
            size_ratio=config.size_ratio,
            center_x_ratio=0.44,
            center_y_ratio=0.50,
        )
        self._solve_and_evaluate()

    def get_preset_config(self) -> PresetConfig:
        return self._preset_cfg

    def reset(self) -> None:
        self.step_count = 0
        self._solve_and_evaluate()

    def resize(self, width: int, height: int) -> None:
        width = max(64, min(1024, int(width)))
        height = max(32, min(512, int(height)))
        if width == self.width and height == self.height:
            return
        self._allocate_buffers(width, height)
        self._solve_and_evaluate()

    def set_obstacle(self, mask: np.ndarray) -> None:
        # Panel method uses analytic contours; keep interface compatible
        del mask

    def get_obstacle_mask(self) -> np.ndarray:
        return self._obstacle_np

    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        needs_resolve = False
        if "u_inlet" in params:
            new_u = float(np.clip(float(params["u_inlet"]), 0.2, 5.0))
            if abs(new_u - self._u_inlet) > 1e-5:
                self._u_inlet = new_u
                needs_resolve = True
        if "n_panels" in params:
            new_n = int(np.clip(int(params["n_panels"]), 40, 160))
            new_n = new_n if new_n % 2 == 0 else new_n + 1
            if new_n != self._n_panels:
                self._n_panels = new_n
                needs_resolve = True
        if "streamline_count" in params:
            new_s = int(np.clip(int(params["streamline_count"]), 8, 40))
            if new_s != self._streamline_count:
                self._streamline_count = new_s
                needs_resolve = True
        if needs_resolve:
            self._solve_and_evaluate()
        return self.get_params()

    def get_params(self) -> dict[str, Any]:
        return {
            "u_inlet": round(self._u_inlet, 2),
            "n_panels": self._n_panels,
            "streamline_count": self._streamline_count,
            "preset": self._preset_cfg.preset,
            "naca_code": self._preset_cfg.naca_code,
            "aoa_deg": round(self._preset_cfg.aoa_deg, 1),
            "size_ratio": round(self._preset_cfg.size_ratio, 3),
            "center_x_ratio": round(self._preset_cfg.center_x_ratio, 4),
            "center_y_ratio": round(self._preset_cfg.center_y_ratio, 4),
        }

    def step(self, substeps: int = 1) -> float:
        # Potential flow is steady-state; return last solve latency without redundant recompute
        del substeps
        return self._last_solve_ms

    def get_field(self, field_name: str, *, as_float32: bool = False) -> FieldData:
        if field_name == "pressure":
            spec = self.supported_fields[1]
            arr = self._cp_np
            min_val, max_val = -1.6, 1.6
        elif field_name == "speed":
            spec = self.supported_fields[2]
            arr = (np.hypot(self._ux_np, self._uy_np) / max(self._u_inlet, 1e-6)).astype(np.float32)
            min_val, max_val = 0.0, 1.85
        else:
            spec = self.supported_fields[0]
            arr = self._stream_np
            min_val, max_val = 0.0, 1.0

        if as_float32:
            return FieldData(
                field_name=spec.name,
                field_id=spec.field_id,
                units=spec.units,
                min_val=min_val,
                max_val=max_val,
                data_f32=arr,
            )

        self._work_f32_nd.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        inv_span = 1.0 / max(max_val - min_val, 1e-6)
        _panel_quantize_kernel(self._work_f32_nd, self._out_q_nd, min_val, inv_span)
        ti.sync()
        arr_u8 = self._out_q_nd.to_numpy().astype(np.uint8)
        return FieldData(
            field_name=spec.name,
            field_id=spec.field_id,
            units=spec.units,
            min_val=min_val,
            max_val=max_val,
            data_u8=arr_u8,
        )

    def get_metrics(self) -> dict[str, Any]:
        sol = self._solution
        cl = float(sol.get("cl", 0.0))
        return {
            "cd": 0.0,
            "cl": round(cl, 4),
            "cl_pressure": round(float(sol.get("cl_pressure", 0.0)), 4),
            "l_over_d": 0.0,
            "residual": 0.0,
            "cm_c4": round(float(sol.get("cm_c4", 0.0)), 4),
            "cp_min": round(float(sol.get("cp_min", 0.0)), 3),
            "cp_max": round(float(sol.get("cp_max", 0.0)), 3),
            "n_panels": self._n_panels,
            "char_length": round(self._char_length, 1),
            "solid_cells": self._solid_cells,
            "cells": self.width * self.height,
            "cp_upper": sol.get("cp_upper", []),
            "cp_lower": sol.get("cp_lower", []),
        }

    def probe(self, x: int, y: int) -> dict[str, Any]:
        col = int(np.clip(x, 0, self.width - 1))
        row = int(np.clip(y, 0, self.height - 1))
        is_solid = bool(self._obstacle_np[row, col])
        ux = float(self._ux_np[row, col])
        uy = float(self._uy_np[row, col])
        cp = float(self._cp_np[row, col])
        speed = math.sqrt(ux * ux + uy * uy) / max(self._u_inlet, 1e-6)
        return {
            "x": col,
            "y": row,
            "phys_y": self.height - 1 - row,
            "is_solid": is_solid,
            "ux": round(ux / max(self._u_inlet, 1e-6), 4),
            "uy": round(uy / max(self._u_inlet, 1e-6), 4),
            "speed": round(speed, 4),
            "vorticity": 0.0,
            "pressure": round(cp, 4),
        }
