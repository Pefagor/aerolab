"""2D Stable Fluids (Semi-Lagrangian Navier-Stokes + Pressure Projection) on Taichi GPU.

Unconditionally stable interactive wind-tunnel solver with RK2 midpoint advection,
Fedkiw vorticity confinement, implicit Jacobi diffusion, and warm-started Poisson
pressure projection.

NOTE: Do NOT add `from __future__ import annotations` to this file — Taichi
inspects live type objects in `@ti.kernel` / `@ti.func` annotations.
"""

import math
import time
from typing import Any

import numpy as np
import taichi as ti

from app.geometry.shapes_2d import PresetConfig, apply_brush_stroke, build_preset_mask
from app.protocol import FIELD_IDS
from app.runtime import init_taichi
from app.solvers.base import BaseSolver, FieldData, FieldSpec


@ti.func
def _sample_bilinear(
    field: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    x: ti.f32,
    y: ti.f32,
    nx: ti.i32,
    ny: ti.i32,
) -> ti.f32:
    xc = ti.min(ti.cast(nx - 2, ti.f32), ti.max(0.0, x))
    yc = ti.min(ti.cast(ny - 2, ti.f32), ti.max(0.0, y))
    i0 = ti.cast(ti.floor(xc), ti.i32)
    j0 = ti.cast(ti.floor(yc), ti.i32)
    fx = xc - ti.cast(i0, ti.f32)
    fy = yc - ti.cast(j0, ti.f32)

    v00 = field[i0, j0] if obs[i0, j0] == 0 else 0.0
    v10 = field[i0 + 1, j0] if obs[i0 + 1, j0] == 0 else 0.0
    v01 = field[i0, j0 + 1] if obs[i0, j0 + 1] == 0 else 0.0
    v11 = field[i0 + 1, j0 + 1] if obs[i0 + 1, j0 + 1] == 0 else 0.0

    return (
        (1.0 - fx) * (1.0 - fy) * v00
        + fx * (1.0 - fy) * v10
        + (1.0 - fx) * fy * v01
        + fx * fy * v11
    )


@ti.kernel
def _sf_init_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=2),
    p: ti.types.ndarray(dtype=ti.f32, ndim=2),
    smoke: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    u_in: ti.f32,
):
    for i, j in ux:
        p[i, j] = 0.0
        smoke[i, j] = 0.0
        if obs[i, j] != 0:
            ux[i, j] = 0.0
            uy[i, j] = 0.0
        else:
            ux[i, j] = u_in
            uy[i, j] = (
                0.005 * u_in * ti.sin(6.2831853 * ti.cast(i, ti.f32) / ti.cast(nx, ti.f32))
                if (0 < i < nx - 1 and 0 < j < ny - 1)
                else 0.0
            )


@ti.kernel
def _sf_advect_vel_kernel(
    ux_src: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy_src: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ux_dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy_dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    u_in: ti.f32,
    dt: ti.f32,
):
    """RK2 midpoint semi-Lagrangian velocity advection with non-negative outflow and speed guard."""
    for i, j in ux_dst:
        if obs[i, j] != 0:
            ux_dst[i, j] = 0.0
            uy_dst[i, j] = 0.0
            continue
        if i <= 1:
            ux_dst[i, j] = u_in
            uy_dst[i, j] = 0.0
            continue
        if i == nx - 1:
            ux_dst[i, j] = ti.max(0.0, ux_src[nx - 2, j])
            uy_dst[i, j] = uy_src[nx - 2, j] * 0.92
            continue

        x = ti.cast(i, ti.f32)
        y = ti.cast(j, ti.f32)
        u0 = ux_src[i, j]
        v0 = uy_src[i, j]

        # RK2 midpoint
        xm = x - 0.5 * dt * u0
        ym = y - 0.5 * dt * v0
        um = _sample_bilinear(ux_src, obs, xm, ym, nx, ny)
        vm = _sample_bilinear(uy_src, obs, xm, ym, nx, ny)

        xb = x - dt * um
        yb = y - dt * vm
        unew = _sample_bilinear(ux_src, obs, xb, yb, nx, ny)
        vnew = _sample_bilinear(uy_src, obs, xb, yb, nx, ny)

        if j == 0 or j == ny - 1:
            vnew = 0.0

        # Guard against unphysical energy spikes in interactive sandbox
        max_spd = ti.max(4.5, 3.2 * u_in)
        s2 = unew * unew + vnew * vnew
        if s2 > max_spd * max_spd:
            sc = max_spd / ti.sqrt(s2)
            unew *= sc
            vnew *= sc

        ux_dst[i, j] = unew
        uy_dst[i, j] = vnew


@ti.kernel
def _sf_advect_smoke_kernel(
    smoke_src: ti.types.ndarray(dtype=ti.f32, ndim=2),
    smoke_dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ux: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    smoke_lines: ti.i32,
    dt: ti.f32,
):
    for i, j in smoke_dst:
        if obs[i, j] != 0:
            smoke_dst[i, j] = 0.0
            continue

        if i <= 2:
            y_frac = (ti.cast(j, ti.f32) + 0.5) / ti.cast(ny, ti.f32)
            s_val = 0.0
            if smoke_lines <= 1:
                s_val = ti.exp(-((y_frac - 0.5) / 0.12) ** 2)
            else:
                span = 0.84
                pos = (y_frac - 0.08) / span * ti.cast(smoke_lines - 1, ti.f32)
                nearest = ti.round(pos)
                if 0.0 <= nearest <= ti.cast(smoke_lines - 1, ti.f32):
                    dist = ti.abs(pos - nearest)
                    s_val = ti.exp(-((dist / 0.22) ** 2))
            smoke_dst[i, j] = s_val
            continue

        x = ti.cast(i, ti.f32)
        y = ti.cast(j, ti.f32)
        xm = x - 0.5 * dt * ux[i, j]
        ym = y - 0.5 * dt * uy[i, j]
        um = _sample_bilinear(ux, obs, xm, ym, nx, ny)
        vm = _sample_bilinear(uy, obs, xm, ym, nx, ny)
        smoke_dst[i, j] = _sample_bilinear(smoke_src, obs, x - dt * um, y - dt * vm, nx, ny) * 0.9993


@ti.kernel
def _sf_curl_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=2),
    curl: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
):
    for i, j in curl:
        val = 0.0
        if 0 < i < nx - 1 and 0 < j < ny - 1 and obs[i, j] == 0:
            if (
                obs[i + 1, j] == 0
                and obs[i - 1, j] == 0
                and obs[i, j + 1] == 0
                and obs[i, j - 1] == 0
            ):
                val = 0.5 * ((uy[i + 1, j] - uy[i - 1, j]) - (ux[i, j + 1] - ux[i, j - 1]))
        curl[i, j] = val


@ti.kernel
def _sf_vorticity_confinement_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=2),
    curl: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    eps: ti.f32,
    dt: ti.f32,
    u_in: ti.f32,
):
    """Calibrated bounded Fedkiw vorticity confinement with wall & outlet sponge exclusion."""
    gain = 0.28 * eps * dt
    lim = ti.max(0.04, 0.06 * u_in) * dt
    for i, j in ux:
        if 3 <= i < nx - 12 and 3 <= j < ny - 3 and obs[i, j] == 0:
            if (
                obs[i + 1, j] == 0
                and obs[i - 1, j] == 0
                and obs[i, j + 1] == 0
                and obs[i, j - 1] == 0
            ):
                gx = 0.5 * (ti.abs(curl[i + 1, j]) - ti.abs(curl[i - 1, j]))
                gy = 0.5 * (ti.abs(curl[i, j + 1]) - ti.abs(curl[i, j - 1]))
                mag = ti.sqrt(gx * gx + gy * gy) + 1e-5
                nx_v = gx / mag
                ny_v = gy / mag
                w = curl[i, j]
                # N x (0, 0, w) = (ny * w, -nx * w), strictly bounded to prevent runaway energy
                fx = ti.min(lim, ti.max(-lim, gain * ny_v * w))
                fy = ti.min(lim, ti.max(-lim, -gain * nx_v * w))
                ux[i, j] += fx
                uy[i, j] += fy


@ti.kernel
def _sf_diffuse_jacobi_kernel(
    src: ti.types.ndarray(dtype=ti.f32, ndim=2),
    dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    rhs: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    alpha: ti.f32,
):
    """One Jacobi iteration of implicit diffusion: (1 + 4*alpha) u - alpha * sum(u_nb) = rhs."""
    for i, j in dst:
        if obs[i, j] != 0:
            dst[i, j] = 0.0
            continue
        if i <= 1 or i == nx - 1:
            dst[i, j] = rhs[i, j]
            continue

        jm = ti.max(0, j - 1)
        jp = ti.min(ny - 1, j + 1)
        s = 0.0
        cnt = 0.0
        if obs[i - 1, j] == 0:
            s += src[i - 1, j]
            cnt += 1.0
        if obs[i + 1, j] == 0:
            s += src[i + 1, j]
            cnt += 1.0
        if obs[i, jm] == 0:
            s += src[i, jm]
            cnt += 1.0
        if obs[i, jp] == 0:
            s += src[i, jp]
            cnt += 1.0

        dst[i, j] = (rhs[i, j] + alpha * s) / (1.0 + alpha * cnt)


@ti.kernel
def _sf_divergence_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=2),
    div: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
):
    for i, j in div:
        if obs[i, j] != 0 or i == 0 or i == nx - 1:
            div[i, j] = 0.0
            continue

        ur = ux[i + 1, j] if obs[i + 1, j] == 0 else 0.0
        ul = ux[i - 1, j] if obs[i - 1, j] == 0 else 0.0
        uu = uy[i, j + 1] if (j + 1 < ny and obs[i, j + 1] == 0) else 0.0
        ud = uy[i, j - 1] if (j - 1 >= 0 and obs[i, j - 1] == 0) else 0.0
        div[i, j] = 0.5 * ((ur - ul) + (uu - ud))


@ti.kernel
def _sf_pressure_rb_sor_kernel(
    p: ti.types.ndarray(dtype=ti.f32, ndim=2),
    div: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    parity: ti.i32,
    omega: ti.f32,
):
    """Race-free Red-Black Gauss-Seidel SOR sweep for Laplacian(p) = div(u)."""
    for i, j in p:
        if ((i + j) & 1) != parity:
            continue
        if obs[i, j] != 0 or i == nx - 1:
            p[i, j] = 0.0
            continue
        if i == 0:
            p[i, j] = p[1, j]
            continue

        p_self = p[i, j]
        pr = p[i + 1, j] if obs[i + 1, j] == 0 else p_self
        pl = p[i - 1, j] if obs[i - 1, j] == 0 else p_self
        pu = p[i, j + 1] if (j + 1 < ny and obs[i, j + 1] == 0) else p_self
        pd = p[i, j - 1] if (j - 1 >= 0 and obs[i, j - 1] == 0) else p_self

        gs = 0.25 * (pr + pl + pu + pd - div[i, j])
        p[i, j] = p_self + omega * (gs - p_self)


@ti.kernel
def _sf_project_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=2),
    p: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    u_in: ti.f32,
):
    """Subtract pressure gradient to enforce divergence-free interior velocity field."""
    for i, j in ux:
        if obs[i, j] != 0:
            ux[i, j] = 0.0
            uy[i, j] = 0.0
            continue
        if i <= 1:
            ux[i, j] = u_in
            uy[i, j] = 0.0
            continue
        if i == nx - 1:
            continue

        p_self = p[i, j]
        pr = p[i + 1, j] if obs[i + 1, j] == 0 else p_self
        pl = p[i - 1, j] if obs[i - 1, j] == 0 else p_self
        pu = p[i, j + 1] if (j + 1 < ny and obs[i, j + 1] == 0) else p_self
        pd = p[i, j - 1] if (j - 1 >= 0 and obs[i, j - 1] == 0) else p_self

        ux[i, j] -= 0.5 * (pr - pl)
        uy[i, j] -= 0.5 * (pu - pd)

        if j == 0 or j == ny - 1:
            uy[i, j] = 0.0


@ti.kernel
def _sf_outlet_bc_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
):
    """Race-free non-negative outflow BC at i = nx - 1 (prevents right-wall backflow)."""
    for j in range(ny):
        if obs[nx - 1, j] == 0:
            ux[nx - 1, j] = ti.max(0.0, ux[nx - 2, j])
            uy[nx - 1, j] = uy[nx - 2, j]
        else:
            ux[nx - 1, j] = 0.0
            uy[nx - 1, j] = 0.0


@ti.kernel
def _sf_reconcile_obstacle_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=2),
    p: ti.types.ndarray(dtype=ti.f32, ndim=2),
    smoke: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
):
    """Clear stale pressure and zero interior fields when obstacle geometry changes."""
    for i, j in p:
        p[i, j] = 0.0
        if obs[i, j] != 0:
            ux[i, j] = 0.0
            uy[i, j] = 0.0
            smoke[i, j] = 0.0


@ti.kernel
def _sf_extract_field_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=2),
    p: ti.types.ndarray(dtype=ti.f32, ndim=2),
    smoke: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    out_f32: ti.types.ndarray(dtype=ti.f32, ndim=2),
    out_q: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    field_id: ti.i32,
    pressure_scale: ti.f32,
    min_val: ti.f32,
    inv_span: ti.f32,
):
    for row, col in out_f32:
        i = col
        j = ny - 1 - row
        val = 0.0
        if obs[i, j] == 0:
            if field_id == 0:
                val = ti.sqrt(ux[i, j] * ux[i, j] + uy[i, j] * uy[i, j])
            elif field_id == 1:
                if 0 < i < nx - 1 and 0 < j < ny - 1:
                    if (
                        obs[i + 1, j] == 0
                        and obs[i - 1, j] == 0
                        and obs[i, j + 1] == 0
                        and obs[i, j - 1] == 0
                    ):
                        val = 0.5 * (
                            (uy[i + 1, j] - uy[i - 1, j]) - (ux[i, j + 1] - ux[i, j - 1])
                        )
            elif field_id == 2:
                val = p[i, j] * pressure_scale
            else:
                val = smoke[i, j]

        out_f32[row, col] = val
        norm = (val - min_val) * inv_span
        clamped = ti.min(1.0, ti.max(0.0, norm))
        out_q[row, col] = ti.cast(clamped * 255.0 + 0.5, ti.i32)


@ti.kernel
def _sf_stats_and_forces_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ux_prev: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy_prev: ti.types.ndarray(dtype=ti.f32, ndim=2),
    p: ti.types.ndarray(dtype=ti.f32, ndim=2),
    div: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    col_stats: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    """Atomic-free per-column reduction for stats, residual, and pressure forces."""
    for i in range(nx):
        max_u = 0.0
        max_div = 0.0
        sum_fx = 0.0
        sum_fy = 0.0
        sum_d2 = 0.0
        sum_u2 = 0.0
        for j in range(ny):
            if obs[i, j] == 0:
                u = ux[i, j]
                v = uy[i, j]
                u2 = u * u + v * v
                s = ti.sqrt(u2)
                dv_abs = ti.abs(div[i, j])
                du = u - ux_prev[i, j]
                dv = v - uy_prev[i, j]
                if s > max_u:
                    max_u = s
                if dv_abs > max_div:
                    max_div = dv_abs
                sum_d2 += du * du + dv * dv
                sum_u2 += u2

                if 1 <= i < nx - 1 and 1 <= j < ny - 1:
                    pv = p[i, j]
                    if obs[i + 1, j] != 0:
                        sum_fx += pv
                    if obs[i - 1, j] != 0:
                        sum_fx -= pv
                    if obs[i, j + 1] != 0:
                        sum_fy += pv
                    if obs[i, j - 1] != 0:
                        sum_fy -= pv
        col_stats[i, 0] = max_u
        col_stats[i, 1] = max_div
        col_stats[i, 2] = sum_fx
        col_stats[i, 3] = sum_fy
        col_stats[i, 4] = sum_d2
        col_stats[i, 5] = sum_u2


class StableFluids2DSolver(BaseSolver):
    """2D Semi-Lagrangian Stable Fluids solver on Taichi GPU."""

    name = "stable_2d"
    label = "2D Stable Fluids (Навье–Стокс)"
    description = (
        "Полулагранжев Навье–Стокс (Jos Stam) с RK2-адвекцией, удержанием вихрей "
        "(vorticity confinement) и проекцией давления на GPU. Безусловно устойчив в песочнице."
    )
    dimension = 2
    supports_brush = True
    supports_presets = True
    default_substeps = 3

    supported_fields = (
        FieldSpec(
            name="vorticity",
            field_id=FIELD_IDS["vorticity"],
            label="Завихрённость",
            units="1/шаг",
            default_colormap="rdbu",
            diverging=True,
        ),
        FieldSpec(
            name="speed",
            field_id=FIELD_IDS["speed"],
            label="Скорость |V|",
            units="яч/шаг",
            default_colormap="turbo",
            diverging=False,
        ),
        FieldSpec(
            name="pressure",
            field_id=FIELD_IDS["pressure"],
            label="Давление p",
            units="отн.",
            default_colormap="rdbu",
            diverging=True,
        ),
        FieldSpec(
            name="smoke",
            field_id=FIELD_IDS["smoke"],
            label="Дым (струи)",
            units="конц.",
            default_colormap="smoke",
            diverging=False,
        ),
    )

    def __init__(self, width: int = 384, height: int = 192) -> None:
        init_taichi()
        super().__init__(width=width, height=height)

        self._u_inlet: float = 1.4
        self._viscosity: float = 0.02
        self._vorticity_eps: float = 0.30
        self._pressure_iters: int = 36
        self._smoke_lines: int = 9
        self._dt: float = 0.55

        self._preset_cfg = PresetConfig(
            preset="cylinder",
            naca_code="2412",
            aoa_deg=0.0,
            size_ratio=0.22,
            center_x_ratio=0.28,
            center_y_ratio=0.50,
        )
        self._char_length: float = 0.22 * height
        self._solid_cells: int = 0

        self._vel_idx: int = 0
        self._p_idx: int = 0
        self._smoke_idx: int = 0

        self._ux_bufs: list[Any] = []
        self._uy_bufs: list[Any] = []
        self._ux_prev_nd: Any = None
        self._uy_prev_nd: Any = None
        self._p_bufs: list[Any] = []
        self._smoke_bufs: list[Any] = []
        self._rhs_nd: Any = None
        self._div_nd: Any = None
        self._curl_nd: Any = None
        self._obs_nd: Any = None
        self._out_f32_nd: Any = None
        self._out_q_nd: Any = None
        self._stats_nd: Any = None
        self._last_substeps: int = 1

        self._obstacle_np: np.ndarray = np.zeros((height, width), dtype=np.uint8)
        self._allocate_buffers(width, height)
        self.apply_preset(self._preset_cfg, reset_flow=True)

    def _allocate_buffers(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        nx, ny = self.width, self.height

        self._ux_bufs = [
            ti.ndarray(dtype=ti.f32, shape=(nx, ny)),
            ti.ndarray(dtype=ti.f32, shape=(nx, ny)),
        ]
        self._uy_bufs = [
            ti.ndarray(dtype=ti.f32, shape=(nx, ny)),
            ti.ndarray(dtype=ti.f32, shape=(nx, ny)),
        ]
        self._ux_prev_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny))
        self._uy_prev_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny))
        self._p_bufs = [
            ti.ndarray(dtype=ti.f32, shape=(nx, ny)),
            ti.ndarray(dtype=ti.f32, shape=(nx, ny)),
        ]
        self._smoke_bufs = [
            ti.ndarray(dtype=ti.f32, shape=(nx, ny)),
            ti.ndarray(dtype=ti.f32, shape=(nx, ny)),
        ]
        self._rhs_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny))
        self._div_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny))
        self._curl_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny))
        self._obs_nd = ti.ndarray(dtype=ti.i32, shape=(nx, ny))

        self._out_f32_nd = ti.ndarray(dtype=ti.f32, shape=(ny, nx))
        self._out_q_nd = ti.ndarray(dtype=ti.i32, shape=(ny, nx))
        self._stats_nd = ti.ndarray(dtype=ti.f32, shape=(nx, 6))

        self._vel_idx = 0
        self._p_idx = 0
        self._smoke_idx = 0

    def _upload_obstacle_mask(self, mask: np.ndarray, *, clear_stale: bool = True) -> None:
        clean = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8)
        clean[:, :4] = 0
        clean[:, -4:] = 0
        clean[:2, :] = 0
        clean[-2:, :] = 0
        self._obstacle_np = clean
        self._solid_cells = int(clean.sum())
        phys = np.ascontiguousarray(np.flipud(clean).T, dtype=np.int32)
        self._obs_nd.from_numpy(phys)
        if clear_stale and self._p_bufs:
            _sf_reconcile_obstacle_kernel(
                self._ux_bufs[self._vel_idx],
                self._uy_bufs[self._vel_idx],
                self._p_bufs[self._p_idx],
                self._smoke_bufs[self._smoke_idx],
                self._obs_nd,
            )
            ti.sync()

    def _init_flow_fields(self) -> None:
        self.step_count = 0
        self._vel_idx = 0
        self._p_idx = 0
        self._smoke_idx = 0
        _sf_init_kernel(
            self._ux_bufs[0],
            self._uy_bufs[0],
            self._p_bufs[0],
            self._smoke_bufs[0],
            self._obs_nd,
            self.width,
            self.height,
            self._u_inlet,
        )
        self._ux_prev_nd.copy_from(self._ux_bufs[0])
        self._uy_prev_nd.copy_from(self._uy_bufs[0])
        ti.sync()

    def apply_preset(self, config: PresetConfig, *, reset_flow: bool = False) -> None:
        self._preset_cfg = config
        mask, char_len = build_preset_mask(self.width, self.height, config)
        self._char_length = char_len
        self._upload_obstacle_mask(mask, clear_stale=not reset_flow)
        if reset_flow:
            self._init_flow_fields()

    def get_preset_config(self) -> PresetConfig:
        return self._preset_cfg

    def paint_stroke(
        self,
        *,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        radius: float,
        erase: bool = False,
    ) -> np.ndarray:
        updated = self._obstacle_np.copy()
        apply_brush_stroke(updated, x0=x0, y0=y0, x1=x1, y1=y1, radius=radius, erase=erase)
        self._upload_obstacle_mask(updated)
        if self._solid_cells > 0:
            ys = np.where(self._obstacle_np.any(axis=1))[0]
            if len(ys) > 0:
                self._char_length = max(8.0, float(ys[-1] - ys[0] + 1))
        return self._obstacle_np

    def clear_obstacles(self) -> None:
        self._preset_cfg = PresetConfig(
            preset="empty",
            naca_code=self._preset_cfg.naca_code,
            aoa_deg=self._preset_cfg.aoa_deg,
            size_ratio=self._preset_cfg.size_ratio,
        )
        self._upload_obstacle_mask(np.zeros((self.height, self.width), dtype=np.uint8))

    def reset(self) -> None:
        self._init_flow_fields()

    def resize(self, width: int, height: int) -> None:
        width = max(64, min(1024, int(width)))
        height = max(32, min(512, int(height)))
        if width == self.width and height == self.height:
            return
        self._obstacle_np = np.zeros((height, width), dtype=np.uint8)
        self._allocate_buffers(width, height)
        self.apply_preset(self._preset_cfg, reset_flow=True)

    def set_obstacle(self, mask: np.ndarray) -> None:
        arr = np.asarray(mask, dtype=np.uint8)
        if arr.shape != (self.height, self.width):
            raise ValueError(
                f"Obstacle mask shape {arr.shape} does not match ({self.height}, {self.width})"
            )
        self._upload_obstacle_mask(arr)

    def get_obstacle_mask(self) -> np.ndarray:
        return self._obstacle_np

    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        if "u_inlet" in params:
            self._u_inlet = float(np.clip(float(params["u_inlet"]), 0.2, 4.0))
        if "viscosity" in params:
            self._viscosity = float(np.clip(float(params["viscosity"]), 0.0, 0.5))
        if "vorticity_eps" in params:
            self._vorticity_eps = float(np.clip(float(params["vorticity_eps"]), 0.0, 1.5))
        if "pressure_iters" in params:
            self._pressure_iters = int(np.clip(int(params["pressure_iters"]), 12, 80))
        if "smoke_lines" in params:
            self._smoke_lines = int(np.clip(int(params["smoke_lines"]), 1, 19))
        return self.get_params()

    def get_params(self) -> dict[str, Any]:
        return {
            "u_inlet": round(self._u_inlet, 3),
            "viscosity": round(self._viscosity, 4),
            "vorticity_eps": round(self._vorticity_eps, 2),
            "pressure_iters": self._pressure_iters,
            "smoke_lines": self._smoke_lines,
            "preset": self._preset_cfg.preset,
            "naca_code": self._preset_cfg.naca_code,
            "aoa_deg": round(self._preset_cfg.aoa_deg, 1),
            "size_ratio": round(self._preset_cfg.size_ratio, 3),
            "center_x_ratio": round(self._preset_cfg.center_x_ratio, 4),
            "center_y_ratio": round(self._preset_cfg.center_y_ratio, 4),
        }

    def step(self, substeps: int = 3) -> float:
        substeps = max(1, min(12, int(substeps)))
        t0 = time.perf_counter()
        self._ux_prev_nd.copy_from(self._ux_bufs[self._vel_idx])
        self._uy_prev_nd.copy_from(self._uy_bufs[self._vel_idx])
        self._last_substeps = substeps
        dt = self._dt

        for _ in range(substeps):
            # 1. RK2 Semi-Lagrangian velocity advection
            v_src = self._vel_idx
            v_dst = 1 - v_src
            _sf_advect_vel_kernel(
                self._ux_bufs[v_src],
                self._uy_bufs[v_src],
                self._ux_bufs[v_dst],
                self._uy_bufs[v_dst],
                self._obs_nd,
                self.width,
                self.height,
                self._u_inlet,
                dt,
            )
            self._vel_idx = v_dst

            # 2. Bounded vorticity confinement (preserves lively eddies without energy blow-up)
            if self._vorticity_eps > 1e-4:
                _sf_curl_kernel(
                    self._ux_bufs[self._vel_idx],
                    self._uy_bufs[self._vel_idx],
                    self._curl_nd,
                    self._obs_nd,
                    self.width,
                    self.height,
                )
                _sf_vorticity_confinement_kernel(
                    self._ux_bufs[self._vel_idx],
                    self._uy_bufs[self._vel_idx],
                    self._curl_nd,
                    self._obs_nd,
                    self.width,
                    self.height,
                    self._vorticity_eps,
                    dt,
                    self._u_inlet,
                )

            # 3. Implicit Jacobi viscous diffusion (4 iterations, scaled by dt)
            if self._viscosity > 1e-5:
                alpha = self._viscosity * dt
                # Diffuse ux
                self._rhs_nd.copy_from(self._ux_bufs[self._vel_idx])
                idx_u = self._vel_idx
                for _ in range(4):
                    nxt = 1 - idx_u
                    _sf_diffuse_jacobi_kernel(
                        self._ux_bufs[idx_u],
                        self._ux_bufs[nxt],
                        self._rhs_nd,
                        self._obs_nd,
                        self.width,
                        self.height,
                        alpha,
                    )
                    idx_u = nxt
                # Diffuse uy
                self._rhs_nd.copy_from(self._uy_bufs[self._vel_idx])
                idx_v = self._vel_idx
                for _ in range(4):
                    nxt = 1 - idx_v
                    _sf_diffuse_jacobi_kernel(
                        self._uy_bufs[idx_v],
                        self._uy_bufs[nxt],
                        self._rhs_nd,
                        self._obs_nd,
                        self.width,
                        self.height,
                        alpha,
                    )
                    idx_v = nxt
                self._vel_idx = idx_u

            # 4. Pressure Poisson projection via fast race-free Red-Black SOR
            _sf_divergence_kernel(
                self._ux_bufs[self._vel_idx],
                self._uy_bufs[self._vel_idx],
                self._div_nd,
                self._obs_nd,
                self.width,
                self.height,
            )
            p_buf = self._p_bufs[self._p_idx]
            omega = 1.72
            for _ in range(self._pressure_iters):
                _sf_pressure_rb_sor_kernel(
                    p_buf, self._div_nd, self._obs_nd, self.width, self.height, 0, omega
                )
                _sf_pressure_rb_sor_kernel(
                    p_buf, self._div_nd, self._obs_nd, self.width, self.height, 1, omega
                )

            _sf_project_kernel(
                self._ux_bufs[self._vel_idx],
                self._uy_bufs[self._vel_idx],
                p_buf,
                self._obs_nd,
                self.width,
                self.height,
                self._u_inlet,
            )
            _sf_outlet_bc_kernel(
                self._ux_bufs[self._vel_idx],
                self._uy_bufs[self._vel_idx],
                self._obs_nd,
                self.width,
                self.height,
            )

            # 5. Advect passive smoke rake ribbons
            s_next = 1 - self._smoke_idx
            _sf_advect_smoke_kernel(
                self._smoke_bufs[self._smoke_idx],
                self._smoke_bufs[s_next],
                self._ux_bufs[self._vel_idx],
                self._uy_bufs[self._vel_idx],
                self._obs_nd,
                self.width,
                self.height,
                self._smoke_lines,
                dt,
            )
            self._smoke_idx = s_next
            self.step_count += 1

        ti.sync()
        return (time.perf_counter() - t0) * 1000.0

    def _field_spec_and_bounds(self, field_name: str) -> tuple[FieldSpec, float, float]:
        u = max(0.25, self._u_inlet)
        if field_name == "vorticity":
            spec = self.supported_fields[0]
            vmax = max(0.08, 0.35 * u)
            return spec, -vmax, vmax
        if field_name == "pressure":
            spec = self.supported_fields[2]
            pmax = max(0.4, 2.2 * u * u)
            return spec, -pmax, pmax
        if field_name == "smoke":
            spec = self.supported_fields[3]
            return spec, 0.0, 1.0

        spec = self.supported_fields[1]
        return spec, 0.0, max(0.5, 1.85 * u)

    def get_field(self, field_name: str, *, as_float32: bool = False) -> FieldData:
        spec, min_val, max_val = self._field_spec_and_bounds(field_name)
        inv_span = 1.0 / max(max_val - min_val, 1e-7)
        _sf_extract_field_kernel(
            self._ux_bufs[self._vel_idx],
            self._uy_bufs[self._vel_idx],
            self._p_bufs[self._p_idx],
            self._smoke_bufs[self._smoke_idx],
            self._obs_nd,
            self._out_f32_nd,
            self._out_q_nd,
            self.width,
            self.height,
            spec.field_id,
            1.0 / self._dt,
            min_val,
            inv_span,
        )
        ti.sync()
        if as_float32:
            arr_f32 = self._out_f32_nd.to_numpy().astype(np.float32, copy=False)
            return FieldData(
                field_name=spec.name,
                field_id=spec.field_id,
                units=spec.units,
                min_val=min_val,
                max_val=max_val,
                data_f32=arr_f32,
            )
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
        # Recompute post-projection divergence so max_div reflects true incompressibility
        _sf_divergence_kernel(
            self._ux_bufs[self._vel_idx],
            self._uy_bufs[self._vel_idx],
            self._div_nd,
            self._obs_nd,
            self.width,
            self.height,
        )
        _sf_stats_and_forces_kernel(
            self._ux_bufs[self._vel_idx],
            self._uy_bufs[self._vel_idx],
            self._ux_prev_nd,
            self._uy_prev_nd,
            self._p_bufs[self._p_idx],
            self._div_nd,
            self._obs_nd,
            self.width,
            self.height,
            self._stats_nd,
        )
        ti.sync()
        stats_np = self._stats_nd.to_numpy()
        max_u = float(stats_np[:, 0].max()) if stats_np.size else 0.0
        max_div = float(stats_np[:, 1].max()) if stats_np.size else 0.0
        inv_dt = 1.0 / self._dt
        fx_lat = (float(stats_np[:, 2].sum()) if stats_np.size else 0.0) * inv_dt
        fy_lat = (float(stats_np[:, 3].sum()) if stats_np.size else 0.0) * inv_dt
        sum_diff2 = max(0.0, float(stats_np[:, 4].sum())) if stats_np.size else 0.0
        sum_u2 = max(0.0, float(stats_np[:, 5].sum())) if stats_np.size else 0.0
        if not math.isfinite(max_u):
            max_u = 0.0
        if not math.isfinite(max_div):
            max_div = 0.0

        residual = math.sqrt(sum_diff2) / (
            math.sqrt(sum_u2) * max(1, self._last_substeps) + 1e-8
        )
        q_ref = 0.5 * (self._u_inlet**2) * max(self._char_length, 1.0)
        if self._solid_cells > 0 and q_ref > 1e-10:
            cd = fx_lat / q_ref
            cl = fy_lat / q_ref
            l_over_d = cl / cd if abs(cd) > 1e-3 else 0.0
        else:
            cd, cl, l_over_d = 0.0, 0.0, 0.0

        eff_nu = max(self._viscosity, 0.005)
        reynolds = (self._u_inlet * self._char_length) / eff_nu
        return {
            "reynolds": round(reynolds, 1),
            "max_speed": round(max_u, 3),
            "max_div": round(max_div, 5),
            "fx_lat": round(fx_lat, 4),
            "fy_lat": round(fy_lat, 4),
            "cd": round(cd, 4),
            "cl": round(cl, 4),
            "l_over_d": round(l_over_d, 3),
            "residual": float(f"{residual:.3e}"),
            "solid_cells": self._solid_cells,
            "char_length": round(self._char_length, 1),
            "cells": self.width * self.height,
        }

    def probe(self, x: int, y: int) -> dict[str, Any]:
        col = int(np.clip(x, 0, self.width - 1))
        row = int(np.clip(y, 0, self.height - 1))
        j = self.height - 1 - row
        is_solid = bool(self._obstacle_np[row, col])

        ux = float(self._ux_bufs[self._vel_idx][col, j])
        uy = float(self._uy_bufs[self._vel_idx][col, j])
        press = float(self._p_bufs[self._p_idx][col, j]) / self._dt
        smoke = float(self._smoke_bufs[self._smoke_idx][col, j])
        speed = math.sqrt(ux * ux + uy * uy)

        vort = 0.0
        if not is_solid and 0 < col < self.width - 1 and 0 < j < self.height - 1:
            vort = 0.5 * (
                float(self._uy_bufs[self._vel_idx][col + 1, j])
                - float(self._uy_bufs[self._vel_idx][col - 1, j])
            ) - 0.5 * (
                float(self._ux_bufs[self._vel_idx][col, j + 1])
                - float(self._ux_bufs[self._vel_idx][col, j - 1])
            )

        return {
            "x": col,
            "y": row,
            "phys_y": j,
            "is_solid": is_solid,
            "ux": round(ux, 3),
            "uy": round(uy, 3),
            "speed": round(speed, 3),
            "vorticity": round(vort, 4),
            "pressure": round(press, 3),
            "smoke": round(smoke, 3),
        }
