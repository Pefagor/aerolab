"""3D Semi-Lagrangian Navier-Stokes (Stable Fluids) solver on Taichi GPU.

Features:
- RK2 semi-Lagrangian velocity advection with free-slip tunnel walls and solid no-slip
- 3D Fedkiw vorticity confinement (N x omega) to preserve 3D trailing vortices
- 3D implicit Jacobi diffusion + warm-started 6-neighbor Jacobi pressure projection
- Atomic-free per-X-slab 3D surface pressure force integration (Cd, Cl, Cs) & residual
- Shared GPU orthogonal slices (XY/XZ/YZ), Q-criterion, 3D tracer particles, and streamlines

Note: Intentionally omits ``from __future__ import annotations`` because Taichi inspects
live type annotations on ``@ti.kernel`` / ``@ti.func`` parameters.
"""

import math
import time
from typing import Any

import numpy as np
import taichi as ti

from app.geometry.shapes_3d import (
    Preset3DConfig,
    build_preset_mask_3d,
    extract_obstacle_slice_display,
)
from app.protocol import FIELD_IDS
from app.solvers.base import BaseSolver, FieldData, FieldSpec
from app.solvers.field_3d_ops import (
    SLICE_AXIS_TO_ID,
    _sample_vel_3d,
    advect_particles_3d_kernel,
    compute_streamlines_3d_kernel,
    compute_upstream_p_ref_kernel,
    extract_slice_3d_kernel,
    extract_volume_3d_kernel,
    init_particles_3d_kernel,
    sample_surface_scalar_3d_kernel,
)


@ti.kernel
def _sf3d_init_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    p: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    u_in: ti.f32,
):
    for i, j, k in ux:
        p[i, j, k] = 0.0
        if obs[i, j, k] != 0:
            ux[i, j, k] = 0.0
            uy[i, j, k] = 0.0
            uz[i, j, k] = 0.0
        else:
            uy0 = 0.0
            uz0 = 0.0
            x_frac = (ti.cast(i, ti.f32) + 0.5) / ti.cast(nx, ti.f32)
            if 0.44 <= x_frac <= 0.66:
                y_frac = (ti.cast(j, ti.f32) + 0.5) / ti.cast(ny, ti.f32)
                z_frac = (ti.cast(k, ti.f32) + 0.5) / ti.cast(nz, ti.f32)
                env = ti.sin((x_frac - 0.44) / 0.22 * 3.14159265)
                uy0 = 0.014 * u_in * env * ti.sin(2.0 * 3.14159265 * y_frac) * ti.cos(
                    2.0 * 3.14159265 * z_frac
                )
                uz0 = 0.010 * u_in * env * ti.cos(2.0 * 3.14159265 * y_frac) * ti.sin(
                    2.0 * 3.14159265 * z_frac
                )
            ux[i, j, k] = u_in
            uy[i, j, k] = uy0
            uz[i, j, k] = uz0


@ti.kernel
def _sf3d_advect_vel_kernel(
    ux_src: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy_src: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz_src: ti.types.ndarray(dtype=ti.f32, ndim=3),
    ux_dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy_dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz_dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    dt: ti.f32,
    u_in: ti.f32,
):
    """RK2 semi-Lagrangian 3D velocity advection with wind-tunnel boundary conditions."""
    for i, j, k in ux_dst:
        if obs[i, j, k] != 0:
            ux_dst[i, j, k] = 0.0
            uy_dst[i, j, k] = 0.0
            uz_dst[i, j, k] = 0.0
            continue

        if i <= 1:
            ux_dst[i, j, k] = u_in
            uy_dst[i, j, k] = 0.0
            uz_dst[i, j, k] = 0.0
            continue

        if i == nx - 1:
            ux_dst[i, j, k] = ti.max(0.0, ux_src[nx - 2, j, k])
            uy_dst[i, j, k] = uy_src[nx - 2, j, k]
            uz_dst[i, j, k] = uz_src[nx - 2, j, k]
            continue

        u0 = ux_src[i, j, k]
        v0 = uy_src[i, j, k]
        w0 = uz_src[i, j, k]

        mx = ti.cast(i, ti.f32) + 0.5 - 0.5 * dt * u0
        my = ti.cast(j, ti.f32) + 0.5 - 0.5 * dt * v0
        mz = ti.cast(k, ti.f32) + 0.5 - 0.5 * dt * w0
        vm = _sample_vel_3d(ux_src, uy_src, uz_src, nx, ny, nz, mx, my, mz)

        bx = ti.cast(i, ti.f32) + 0.5 - dt * vm[0]
        by = ti.cast(j, ti.f32) + 0.5 - dt * vm[1]
        bz = ti.cast(k, ti.f32) + 0.5 - dt * vm[2]
        v_adv = _sample_vel_3d(ux_src, uy_src, uz_src, nx, ny, nz, bx, by, bz)

        nx_u = v_adv[0]
        ny_u = v_adv[1]
        nz_u = v_adv[2]
        if j == 0 or j == ny - 1:
            ny_u = 0.0
        if k == 0 or k == nz - 1:
            nz_u = 0.0

        # Guard against excessive velocities in interactive sandbox
        max_spd = ti.max(6.0, 5.0 * u_in)
        s2 = nx_u * nx_u + ny_u * ny_u + nz_u * nz_u
        if s2 > max_spd * max_spd:
            sc = max_spd / ti.sqrt(s2)
            nx_u *= sc
            ny_u *= sc
            nz_u *= sc

        ux_dst[i, j, k] = nx_u
        uy_dst[i, j, k] = ny_u
        uz_dst[i, j, k] = nz_u


@ti.kernel
def _sf3d_curl_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    wx: ti.types.ndarray(dtype=ti.f32, ndim=3),
    wy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    wz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    wmag: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
):
    for i, j, k in wmag:
        if (
            obs[i, j, k] != 0
            or i == 0
            or i == nx - 1
            or j == 0
            or j == ny - 1
            or k == 0
            or k == nz - 1
        ):
            wx[i, j, k] = 0.0
            wy[i, j, k] = 0.0
            wz[i, j, k] = 0.0
            wmag[i, j, k] = 0.0
            continue

        cx = 0.5 * (uz[i, j + 1, k] - uz[i, j - 1, k]) - 0.5 * (
            uy[i, j, k + 1] - uy[i, j, k - 1]
        )
        cy = 0.5 * (ux[i, j, k + 1] - ux[i, j, k - 1]) - 0.5 * (
            uz[i + 1, j, k] - uz[i - 1, j, k]
        )
        cz = 0.5 * (uy[i + 1, j, k] - uy[i - 1, j, k]) - 0.5 * (
            ux[i, j + 1, k] - ux[i, j - 1, k]
        )
        wx[i, j, k] = cx
        wy[i, j, k] = cy
        wz[i, j, k] = cz
        wmag[i, j, k] = ti.sqrt(cx * cx + cy * cy + cz * cz)


@ti.kernel
def _sf3d_vorticity_confinement_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    wx: ti.types.ndarray(dtype=ti.f32, ndim=3),
    wy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    wz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    wmag: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    eps: ti.f32,
    dt: ti.f32,
):
    """Apply 3D Fedkiw vorticity confinement force eps * (N x omega) * dt."""
    for i, j, k in ux:
        if (
            obs[i, j, k] != 0
            or i <= 2
            or i >= nx - 6
            or j <= 1
            or j >= ny - 2
            or k <= 1
            or k >= nz - 2
        ):
            continue
        if (
            obs[i + 1, j, k] != 0
            or obs[i - 1, j, k] != 0
            or obs[i, j + 1, k] != 0
            or obs[i, j - 1, k] != 0
            or obs[i, j, k + 1] != 0
            or obs[i, j, k - 1] != 0
        ):
            continue

        gx = 0.5 * (wmag[i + 1, j, k] - wmag[i - 1, j, k])
        gy = 0.5 * (wmag[i, j + 1, k] - wmag[i, j - 1, k])
        gz = 0.5 * (wmag[i, j, k + 1] - wmag[i, j, k - 1])
        glen = ti.sqrt(gx * gx + gy * gy + gz * gz) + 1e-5
        nx_v = gx / glen
        ny_v = gy / glen
        nz_v = gz / glen

        ox = wx[i, j, k]
        oy = wy[i, j, k]
        oz = wz[i, j, k]

        # Calibrated bounded N x omega (prevents runaway energy amplification at low viscosity)
        gain = 0.40 * eps * dt
        lim = 0.10 * dt
        fx = (ny_v * oz - nz_v * oy) * gain
        fy = (nz_v * ox - nx_v * oz) * gain
        fz = (nx_v * oy - ny_v * ox) * gain

        ux[i, j, k] += ti.min(lim, ti.max(-lim, fx))
        uy[i, j, k] += ti.min(lim, ti.max(-lim, fy))
        uz[i, j, k] += ti.min(lim, ti.max(-lim, fz))


@ti.kernel
def _sf3d_diffuse_jacobi_kernel(
    src: ti.types.ndarray(dtype=ti.f32, ndim=3),
    dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
    rhs: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    alpha: ti.f32,
):
    """One Jacobi iteration of 3D implicit viscous diffusion."""
    for i, j, k in dst:
        if obs[i, j, k] != 0:
            dst[i, j, k] = 0.0
            continue
        if i <= 1 or i == nx - 1:
            dst[i, j, k] = rhs[i, j, k]
            continue

        jm = ti.max(0, j - 1)
        jp = ti.min(ny - 1, j + 1)
        km = ti.max(0, k - 1)
        kp = ti.min(nz - 1, k + 1)

        s = 0.0
        cnt = 0.0
        if obs[i - 1, j, k] == 0:
            s += src[i - 1, j, k]
            cnt += 1.0
        if obs[i + 1, j, k] == 0:
            s += src[i + 1, j, k]
            cnt += 1.0
        if obs[i, jm, k] == 0:
            s += src[i, jm, k]
            cnt += 1.0
        if obs[i, jp, k] == 0:
            s += src[i, jp, k]
            cnt += 1.0
        if obs[i, j, km] == 0:
            s += src[i, j, km]
            cnt += 1.0
        if obs[i, j, kp] == 0:
            s += src[i, j, kp]
            cnt += 1.0

        dst[i, j, k] = (rhs[i, j, k] + alpha * s) / (1.0 + alpha * cnt)


@ti.kernel
def _sf3d_divergence_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    div: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
):
    for i, j, k in div:
        if obs[i, j, k] != 0 or i == 0 or i == nx - 1:
            div[i, j, k] = 0.0
            continue

        ur = ux[i + 1, j, k] if obs[i + 1, j, k] == 0 else 0.0
        ul = ux[i - 1, j, k] if obs[i - 1, j, k] == 0 else 0.0
        uu = uy[i, j + 1, k] if (j + 1 < ny and obs[i, j + 1, k] == 0) else 0.0
        ud = uy[i, j - 1, k] if (j - 1 >= 0 and obs[i, j - 1, k] == 0) else 0.0
        uf = uz[i, j, k + 1] if (k + 1 < nz and obs[i, j, k + 1] == 0) else 0.0
        ub = uz[i, j, k - 1] if (k - 1 >= 0 and obs[i, j, k - 1] == 0) else 0.0
        div[i, j, k] = 0.5 * ((ur - ul) + (uu - ud) + (uf - ub))


@ti.kernel
def _sf3d_pressure_jacobi_kernel(
    p_src: ti.types.ndarray(dtype=ti.f32, ndim=3),
    p_dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
    div: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
):
    """One Jacobi iteration of 3D pressure Poisson Laplacian(p) = div(u)."""
    for i, j, k in p_dst:
        if obs[i, j, k] != 0 or i == nx - 1:
            p_dst[i, j, k] = 0.0
            continue
        if i == 0:
            p_dst[i, j, k] = p_src[1, j, k]
            continue

        ps = p_src[i, j, k]
        pr = p_src[i + 1, j, k] if obs[i + 1, j, k] == 0 else ps
        pl = p_src[i - 1, j, k] if obs[i - 1, j, k] == 0 else ps
        pu = p_src[i, j + 1, k] if (j + 1 < ny and obs[i, j + 1, k] == 0) else ps
        pd = p_src[i, j - 1, k] if (j - 1 >= 0 and obs[i, j - 1, k] == 0) else ps
        pf = p_src[i, j, k + 1] if (k + 1 < nz and obs[i, j, k + 1] == 0) else ps
        pb = p_src[i, j, k - 1] if (k - 1 >= 0 and obs[i, j, k - 1] == 0) else ps

        p_dst[i, j, k] = (pr + pl + pu + pd + pf + pb - div[i, j, k]) / 6.0


@ti.kernel
def _sf3d_project_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    p: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    u_in: ti.f32,
):
    """Subtract 3D pressure gradient to enforce divergence-free velocity field."""
    for i, j, k in ux:
        if obs[i, j, k] != 0:
            ux[i, j, k] = 0.0
            uy[i, j, k] = 0.0
            uz[i, j, k] = 0.0
            continue
        if i <= 1:
            ux[i, j, k] = u_in
            uy[i, j, k] = 0.0
            uz[i, j, k] = 0.0
            continue
        if i == nx - 1:
            continue

        ps = p[i, j, k]
        pr = p[i + 1, j, k] if obs[i + 1, j, k] == 0 else ps
        pl = p[i - 1, j, k] if obs[i - 1, j, k] == 0 else ps
        pu = p[i, j + 1, k] if (j + 1 < ny and obs[i, j + 1, k] == 0) else ps
        pd = p[i, j - 1, k] if (j - 1 >= 0 and obs[i, j - 1, k] == 0) else ps
        pf = p[i, j, k + 1] if (k + 1 < nz and obs[i, j, k + 1] == 0) else ps
        pb = p[i, j, k - 1] if (k - 1 >= 0 and obs[i, j, k - 1] == 0) else ps

        ux[i, j, k] -= 0.5 * (pr - pl)
        uy[i, j, k] -= 0.5 * (pu - pd)
        uz[i, j, k] -= 0.5 * (pf - pb)

        if j == 0 or j == ny - 1:
            uy[i, j, k] = 0.0
        if k == 0 or k == nz - 1:
            uz[i, j, k] = 0.0


@ti.kernel
def _sf3d_outlet_bc_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
):
    """Race-free non-negative outflow BC on right outlet plane i = nx - 1."""
    for j, k in ti.ndrange(ny, nz):
        if obs[nx - 1, j, k] == 0:
            ux[nx - 1, j, k] = ti.max(0.0, ux[nx - 2, j, k])
            uy[nx - 1, j, k] = uy[nx - 2, j, k]
            uz[nx - 1, j, k] = uz[nx - 2, j, k]
        else:
            ux[nx - 1, j, k] = 0.0
            uy[nx - 1, j, k] = 0.0
            uz[nx - 1, j, k] = 0.0


@ti.kernel
def _sf3d_stats_and_forces_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    ux_prev: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy_prev: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz_prev: ti.types.ndarray(dtype=ti.f32, ndim=3),
    p: ti.types.ndarray(dtype=ti.f32, ndim=3),
    div: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    slab_stats: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    """Atomic-free per-X-slab stats, residual, and 6-face surface pressure forces."""
    for i in range(nx):
        max_u = 0.0
        max_div = 0.0
        sum_fx = 0.0
        sum_fy = 0.0
        sum_fz = 0.0
        sum_d2 = 0.0
        sum_u2 = 0.0
        for j in range(ny):
            for k in range(nz):
                if obs[i, j, k] == 0:
                    u = ux[i, j, k]
                    v = uy[i, j, k]
                    w = uz[i, j, k]
                    u2 = u * u + v * v + w * w
                    s = ti.sqrt(u2)
                    dv_abs = ti.abs(div[i, j, k])
                    du = u - ux_prev[i, j, k]
                    dv = v - uy_prev[i, j, k]
                    dw = w - uz_prev[i, j, k]
                    if s > max_u:
                        max_u = s
                    if dv_abs > max_div:
                        max_div = dv_abs
                    sum_d2 += du * du + dv * dv + dw * dw
                    sum_u2 += u2

                    if 1 <= i < nx - 1 and 1 <= j < ny - 1 and 1 <= k < nz - 1:
                        pv = p[i, j, k]
                        if obs[i + 1, j, k] != 0:
                            sum_fx += pv
                        if obs[i - 1, j, k] != 0:
                            sum_fx -= pv
                        if obs[i, j + 1, k] != 0:
                            sum_fy += pv
                        if obs[i, j - 1, k] != 0:
                            sum_fy -= pv
                        if obs[i, j, k + 1] != 0:
                            sum_fz += pv
                        if obs[i, j, k - 1] != 0:
                            sum_fz -= pv
        slab_stats[i, 0] = max_u
        slab_stats[i, 1] = max_div
        slab_stats[i, 2] = sum_fx
        slab_stats[i, 3] = sum_fy
        slab_stats[i, 4] = sum_fz
        slab_stats[i, 5] = sum_d2
        slab_stats[i, 6] = sum_u2


class StableFluids3DSolver(BaseSolver):
    """3D Semi-Lagrangian Stable Fluids Navier-Stokes solver on Taichi GPU."""

    name = "stable_3d"
    label = "3D Stable Fluids (Навье–Стокс)"
    description = (
        "Трёхмерный полулагранжев Навье–Стокс (Jos Stam) с RK2-адвекцией, "
        "3D удержанием вихрей (vorticity confinement) и проекцией давления на GPU. "
        "Безусловно устойчив в песочнице при любых скоростях."
    )
    dimension = 3
    supports_brush = False
    supports_presets = True
    is_steady = False
    default_substeps = 1

    supported_fields = (
        FieldSpec(
            name="vorticity",
            field_id=FIELD_IDS["vorticity"],
            label="Завихрённость ω⊥",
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
            name="q_criterion",
            field_id=FIELD_IDS["q_criterion"],
            label="Q-критерий вихрей",
            units="1/шаг²",
            default_colormap="viridis",
            diverging=False,
        ),
    )

    def __init__(
        self,
        width: int = 96,
        height: int = 48,
        depth: int | None = None,
        *,
        u_inlet: float = 1.2,
        viscosity: float = 0.015,
        vorticity_eps: float = 0.25,
        pressure_iters: int = 24,
        n_particles: int = 1536,
    ) -> None:
        d = int(depth) if depth is not None else int(height)
        super().__init__(width, height)
        self.depth = max(24, min(128, d))
        self._u_inlet = float(u_inlet)
        self._viscosity = float(viscosity)
        self._vorticity_eps = float(vorticity_eps)
        self._pressure_iters = int(pressure_iters)
        self._dt = 0.45
        self._n_particles = max(128, min(8192, int(n_particles)))

        self._slice_axis: str = "xy"
        self._slice_pos: float = 0.50

        self._preset_cfg = Preset3DConfig(preset="sphere", size_ratio=0.32)
        self._obstacle_3d = np.zeros((self.width, self.height, self.depth), dtype=np.uint8)
        self._solid_cells = 0
        self._char_length = 16.0
        self._ref_area = 200.0
        self._frontal_area = 200.0
        self._last_substeps = 1

        self._allocate_buffers(self.width, self.height, self.depth)
        self.apply_preset_3d(self._preset_cfg, reset_flow=True)

    def _allocate_buffers(self, nx: int, ny: int, nz: int) -> None:
        self.width = nx
        self.height = ny
        self.depth = nz

        self._ux_bufs = [
            ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz)),
            ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz)),
        ]
        self._uy_bufs = [
            ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz)),
            ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz)),
        ]
        self._uz_bufs = [
            ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz)),
            ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz)),
        ]
        self._ux_prev_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._uy_prev_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._uz_prev_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))

        self._p_bufs = [
            ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz)),
            ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz)),
        ]
        self._rhs_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._div_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._wx_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._wy_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._wz_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._wmag_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._obs_nd = ti.ndarray(dtype=ti.i32, shape=(nx, ny, nz))

        self._slice_f32: dict[str, Any] = {
            "xy": ti.ndarray(dtype=ti.f32, shape=(ny, nx)),
            "xz": ti.ndarray(dtype=ti.f32, shape=(nz, nx)),
            "yz": ti.ndarray(dtype=ti.f32, shape=(ny, nz)),
        }
        self._slice_q: dict[str, Any] = {
            "xy": ti.ndarray(dtype=ti.i32, shape=(ny, nx)),
            "xz": ti.ndarray(dtype=ti.i32, shape=(nz, nx)),
            "yz": ti.ndarray(dtype=ti.i32, shape=(ny, nz)),
        }
        self._stats_nd = ti.ndarray(dtype=ti.f32, shape=(nx, 7))
        self._particles_nd = ti.ndarray(dtype=ti.f32, shape=(self._n_particles, 4))
        self._vol_nd: Any = None
        self._p_ref_nd = ti.ndarray(dtype=ti.f32, shape=(1,))
        self._stream_cache_key: tuple[int, int] = (0, 0)
        self._stream_lines_nd: Any = None
        self._stream_len_nd: Any = None
        self._surf_n_verts: int = 0
        self._surf_verts_nd: Any = None
        self._surf_norms_nd: Any = None
        self._surf_q_nd: Any = None

        self._vel_idx = 0
        self._p_idx = 0

    def _slice_index(self, axis: str | None = None, pos: float | None = None) -> int:
        ax = (axis or self._slice_axis).lower()
        p = self._slice_pos if pos is None else float(np.clip(pos, 0.0, 1.0))
        if ax == "xz":
            return int(np.clip(round(p * (self.height - 1)), 0, self.height - 1))
        if ax == "yz":
            return int(np.clip(round(p * (self.width - 1)), 0, self.width - 1))
        return int(np.clip(round(p * (self.depth - 1)), 0, self.depth - 1))

    def _init_flow_fields(self) -> None:
        self.step_count = 0
        self._vel_idx = 0
        self._p_idx = 0
        _sf3d_init_kernel(
            self._ux_bufs[0],
            self._uy_bufs[0],
            self._uz_bufs[0],
            self._p_bufs[0],
            self._obs_nd,
            self.width,
            self.height,
            self.depth,
            self._u_inlet,
        )
        self._ux_prev_nd.copy_from(self._ux_bufs[0])
        self._uy_prev_nd.copy_from(self._uy_bufs[0])
        self._uz_prev_nd.copy_from(self._uz_bufs[0])
        init_particles_3d_kernel(
            self._particles_nd,
            self.width,
            self.height,
            self.depth,
            self._n_particles,
        )
        ti.sync()

    def apply_preset_3d(self, config: Preset3DConfig, *, reset_flow: bool = True) -> None:
        self._preset_cfg = config
        geom = build_preset_mask_3d(self.width, self.height, self.depth, config)
        self._obstacle_3d = geom.mask
        self._solid_cells = geom.solid_cells
        self._char_length = geom.char_length
        self._ref_area = geom.ref_area
        self._frontal_area = geom.frontal_area
        self._obs_nd.from_numpy(self._obstacle_3d.astype(np.int32))
        if reset_flow:
            self._init_flow_fields()
        else:
            ti.sync()

    def get_preset_3d_config(self) -> Preset3DConfig:
        return self._preset_cfg

    def set_obstacle_3d(
        self,
        mask_3d: np.ndarray,
        *,
        char_length: float | None = None,
        ref_area: float | None = None,
        reset_flow: bool = True,
    ) -> None:
        arr = (np.asarray(mask_3d, dtype=np.uint8) > 0).astype(np.uint8)
        if arr.shape != (self.width, self.height, self.depth):
            raise ValueError(
                f"3D mask shape {arr.shape} != ({self.width}, {self.height}, {self.depth})"
            )
        arr[:4, :, :] = 0
        arr[-4:, :, :] = 0
        arr[:, :2, :] = 0
        arr[:, -2:, :] = 0
        arr[:, :, :2] = 0
        arr[:, :, -2:] = 0
        self._obstacle_3d = np.ascontiguousarray(arr, dtype=np.uint8)
        self._solid_cells = int(arr.sum())
        self._frontal_area = float(arr.any(axis=0).sum())
        self._ref_area = (
            float(ref_area) if ref_area is not None else max(1.0, self._frontal_area)
        )
        self._char_length = (
            float(char_length)
            if char_length is not None
            else max(6.0, math.sqrt(max(1.0, self._frontal_area)))
        )
        self._obs_nd.from_numpy(self._obstacle_3d.astype(np.int32))
        if reset_flow:
            self._init_flow_fields()
        else:
            ti.sync()

    def set_obstacle(self, mask: np.ndarray) -> None:
        arr = np.asarray(mask, dtype=np.uint8)
        if arr.ndim == 3:
            self.set_obstacle_3d(arr, reset_flow=True)

    def get_obstacle_mask(self) -> np.ndarray:
        return extract_obstacle_slice_display(
            self._obstacle_3d,
            self._slice_axis,
            self._slice_index(),
        )

    def get_obstacle_volume(self) -> np.ndarray:
        return self._obstacle_3d

    def reset(self) -> None:
        self._init_flow_fields()

    def resize(self, width: int, height: int, depth: int | None = None) -> None:
        nx = max(48, min(192, int(width)))
        ny = max(24, min(128, int(height)))
        nz = max(24, min(128, int(depth) if depth is not None else ny))
        if nx == self.width and ny == self.height and nz == self.depth:
            return
        self._allocate_buffers(nx, ny, nz)
        self.apply_preset_3d(self._preset_cfg, reset_flow=True)

    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        if "u_inlet" in params:
            self._u_inlet = float(np.clip(float(params["u_inlet"]), 0.2, 4.0))
        if "viscosity" in params:
            self._viscosity = float(np.clip(float(params["viscosity"]), 0.0, 0.35))
        if "vorticity_eps" in params:
            self._vorticity_eps = float(np.clip(float(params["vorticity_eps"]), 0.0, 1.0))
        if "pressure_iters" in params:
            self._pressure_iters = int(np.clip(int(params["pressure_iters"]), 10, 80))
        if "slice_axis" in params:
            ax = str(params["slice_axis"]).lower()
            if ax in SLICE_AXIS_TO_ID:
                self._slice_axis = ax
        if "slice_pos" in params:
            self._slice_pos = float(np.clip(float(params["slice_pos"]), 0.0, 1.0))
        return self.get_params()

    def get_params(self) -> dict[str, Any]:
        return {
            "u_inlet": round(self._u_inlet, 3),
            "viscosity": round(self._viscosity, 4),
            "vorticity_eps": round(self._vorticity_eps, 3),
            "pressure_iters": self._pressure_iters,
            "slice_axis": self._slice_axis,
            "slice_pos": round(self._slice_pos, 3),
            "slice_index": self._slice_index(),
            "preset_3d": self._preset_cfg.preset,
            "naca_code": self._preset_cfg.naca_code,
            "pitch_deg": round(self._preset_cfg.pitch_deg, 1),
            "yaw_deg": round(self._preset_cfg.yaw_deg, 1),
            "roll_deg": round(self._preset_cfg.roll_deg, 1),
            "size_ratio": round(self._preset_cfg.size_ratio, 3),
            "span_ratio": round(self._preset_cfg.span_ratio, 3),
            "depth": self.depth,
        }

    def get_info(self) -> dict[str, Any]:
        info = super().get_info()
        info["depth"] = self.depth
        info["grid_3d"] = [self.width, self.height, self.depth]
        info["n_particles"] = self._n_particles
        return info

    def _diffuse_component(self, bufs: list[Any], idx: int, alpha: float) -> int:
        self._rhs_nd.copy_from(bufs[idx])
        cur = idx
        for _ in range(4):
            nxt = 1 - cur
            _sf3d_diffuse_jacobi_kernel(
                bufs[cur],
                bufs[nxt],
                self._rhs_nd,
                self._obs_nd,
                self.width,
                self.height,
                self.depth,
                alpha,
            )
            cur = nxt
        return cur

    def step(self, substeps: int = 1) -> float:
        substeps = max(1, min(6, int(substeps)))
        dt = self._dt
        t0 = time.perf_counter()

        self._ux_prev_nd.copy_from(self._ux_bufs[self._vel_idx])
        self._uy_prev_nd.copy_from(self._uy_bufs[self._vel_idx])
        self._uz_prev_nd.copy_from(self._uz_bufs[self._vel_idx])

        for _ in range(substeps):
            src = self._vel_idx
            dst = 1 - src

            # 1. RK2 Semi-Lagrangian Advection
            _sf3d_advect_vel_kernel(
                self._ux_bufs[src],
                self._uy_bufs[src],
                self._uz_bufs[src],
                self._ux_bufs[dst],
                self._uy_bufs[dst],
                self._uz_bufs[dst],
                self._obs_nd,
                self.width,
                self.height,
                self.depth,
                dt,
                self._u_inlet,
            )
            self._vel_idx = dst

            # 2. 3D Vorticity Confinement
            if self._vorticity_eps > 1e-4:
                _sf3d_curl_kernel(
                    self._ux_bufs[self._vel_idx],
                    self._uy_bufs[self._vel_idx],
                    self._uz_bufs[self._vel_idx],
                    self._wx_nd,
                    self._wy_nd,
                    self._wz_nd,
                    self._wmag_nd,
                    self._obs_nd,
                    self.width,
                    self.height,
                    self.depth,
                )
                _sf3d_vorticity_confinement_kernel(
                    self._ux_bufs[self._vel_idx],
                    self._uy_bufs[self._vel_idx],
                    self._uz_bufs[self._vel_idx],
                    self._wx_nd,
                    self._wy_nd,
                    self._wz_nd,
                    self._wmag_nd,
                    self._obs_nd,
                    self.width,
                    self.height,
                    self.depth,
                    self._vorticity_eps,
                    dt,
                )

            # 3. Implicit 3D Diffusion (if viscosity > 0)
            alpha = self._viscosity * dt
            if alpha > 1e-5:
                v_idx = self._vel_idx
                ix = self._diffuse_component(self._ux_bufs, v_idx, alpha)
                iy = self._diffuse_component(self._uy_bufs, v_idx, alpha)
                iz = self._diffuse_component(self._uz_bufs, v_idx, alpha)
                # 4 iterations is even -> ix == iy == iz == v_idx
                self._vel_idx = ix
                assert ix == iy == iz

            # 4. Divergence & 3D Jacobi Pressure Projection
            _sf3d_divergence_kernel(
                self._ux_bufs[self._vel_idx],
                self._uy_bufs[self._vel_idx],
                self._uz_bufs[self._vel_idx],
                self._div_nd,
                self._obs_nd,
                self.width,
                self.height,
                self.depth,
            )
            for _ in range(self._pressure_iters):
                p_src = self._p_bufs[self._p_idx]
                p_dst = self._p_bufs[1 - self._p_idx]
                _sf3d_pressure_jacobi_kernel(
                    p_src,
                    p_dst,
                    self._div_nd,
                    self._obs_nd,
                    self.width,
                    self.height,
                    self.depth,
                )
                self._p_idx = 1 - self._p_idx

            _sf3d_project_kernel(
                self._ux_bufs[self._vel_idx],
                self._uy_bufs[self._vel_idx],
                self._uz_bufs[self._vel_idx],
                self._p_bufs[self._p_idx],
                self._obs_nd,
                self.width,
                self.height,
                self.depth,
                self._u_inlet,
            )
            _sf3d_outlet_bc_kernel(
                self._ux_bufs[self._vel_idx],
                self._uy_bufs[self._vel_idx],
                self._uz_bufs[self._vel_idx],
                self._obs_nd,
                self.width,
                self.height,
                self.depth,
            )
            self.step_count += 1

        # Advect 3D tracer particles on GPU (post-projection divergence computed on demand in get_metrics)
        advect_particles_3d_kernel(
            self._particles_nd,
            self._ux_bufs[self._vel_idx],
            self._uy_bufs[self._vel_idx],
            self._uz_bufs[self._vel_idx],
            self._obs_nd,
            self.width,
            self.height,
            self.depth,
            self._n_particles,
            dt * float(substeps),
            self.step_count,
        )

        ti.sync()
        self._last_substeps = substeps
        return (time.perf_counter() - t0) * 1000.0

    def _field_spec_and_bounds(self, field_name: str) -> tuple[FieldSpec, float, float]:
        u = max(0.3, self._u_inlet)
        if field_name == "vorticity":
            spec = self.supported_fields[0]
            vmax = max(0.15, 0.42 * u)
            return spec, -vmax, vmax
        if field_name == "pressure":
            spec = self.supported_fields[2]
            pmax = max(0.15, 0.9 * u * u)
            return spec, -pmax, pmax
        if field_name == "q_criterion":
            spec = self.supported_fields[3]
            qmax = max(0.01, 0.08 * u * u)
            return spec, 0.0, qmax
        spec = self.supported_fields[1]
        return spec, 0.0, max(0.5, 1.85 * u)

    def get_slice(
        self,
        field_name: str,
        *,
        axis: str | None = None,
        pos: float | None = None,
        as_float32: bool = False,
    ) -> FieldData:
        ax = (axis or self._slice_axis).lower()
        if ax not in SLICE_AXIS_TO_ID:
            ax = "xy"
        slice_idx = self._slice_index(ax, pos)
        spec, min_val, max_val = self._field_spec_and_bounds(field_name)
        inv_span = 1.0 / max(max_val - min_val, 1e-8)

        out_f32 = self._slice_f32[ax]
        out_q = self._slice_q[ax]
        inv_dt = 1.0 / max(self._dt, 1e-6)
        extract_slice_3d_kernel(
            self._ux_bufs[self._vel_idx],
            self._uy_bufs[self._vel_idx],
            self._uz_bufs[self._vel_idx],
            self._p_bufs[self._p_idx],
            self._obs_nd,
            out_f32,
            out_q,
            self.width,
            self.height,
            self.depth,
            SLICE_AXIS_TO_ID[ax],
            slice_idx,
            spec.field_id,
            0,
            inv_dt,
            min_val,
            inv_span,
        )
        ti.sync()
        if as_float32:
            return FieldData(
                field_name=spec.name,
                field_id=spec.field_id,
                units=spec.units,
                min_val=min_val,
                max_val=max_val,
                data_f32=out_f32.to_numpy().astype(np.float32, copy=False),
            )
        return FieldData(
            field_name=spec.name,
            field_id=spec.field_id,
            units=spec.units,
            min_val=min_val,
            max_val=max_val,
            data_u8=out_q.to_numpy().astype(np.uint8),
        )

    def get_field(self, field_name: str, *, as_float32: bool = False) -> FieldData:
        return self.get_slice(field_name, as_float32=as_float32)

    def get_volume_f32(self, field_name: str = "speed") -> np.ndarray:
        spec, _, _ = self._field_spec_and_bounds(field_name)
        if self._vol_nd is None:
            self._vol_nd = ti.ndarray(dtype=ti.f32, shape=(self.width, self.height, self.depth))
        inv_dt = 1.0 / max(self._dt, 1e-6)
        extract_volume_3d_kernel(
            self._ux_bufs[self._vel_idx],
            self._uy_bufs[self._vel_idx],
            self._uz_bufs[self._vel_idx],
            self._p_bufs[self._p_idx],
            self._obs_nd,
            self._vol_nd,
            self.width,
            self.height,
            self.depth,
            spec.field_id,
            0,
            inv_dt,
        )
        ti.sync()
        return self._vol_nd.to_numpy().astype(np.float32, copy=False)

    def set_display_mesh(self, positions_centered: np.ndarray, normals: np.ndarray) -> None:
        pos = np.asarray(positions_centered, dtype=np.float32)
        nrm = np.asarray(normals, dtype=np.float32)
        n = int(pos.shape[0]) if pos.ndim == 2 and pos.shape[1] == 3 else 0
        if n == 0 or nrm.shape != (n, 3):
            self._surf_n_verts = 0
            return
        shift = np.array([0.5 * self.width, 0.5 * self.height, 0.5 * self.depth], dtype=np.float32)
        phys_verts = np.ascontiguousarray(pos + shift, dtype=np.float32)
        unit_norms = np.ascontiguousarray(nrm, dtype=np.float32)
        if self._surf_verts_nd is None or self._surf_n_verts != n:
            self._surf_verts_nd = ti.ndarray(dtype=ti.f32, shape=(n, 3))
            self._surf_norms_nd = ti.ndarray(dtype=ti.f32, shape=(n, 3))
            self._surf_q_nd = ti.ndarray(dtype=ti.i32, shape=(n,))
        self._surf_verts_nd.from_numpy(phys_verts)
        self._surf_norms_nd.from_numpy(unit_norms)
        self._surf_n_verts = n

    def get_surface_scalar_u8(self, mode: str = "cp") -> tuple[np.ndarray, float, float] | None:
        if self._surf_n_verts <= 0 or self._surf_verts_nd is None:
            return None
        mode_id = 1 if mode == "speed" else 0
        if mode_id == 0:
            min_v, max_v = -1.6, 1.2
        else:
            min_v, max_v = 0.0, 1.65
        inv_span = 1.0 / (max_v - min_v)
        inv_dt = 1.0 / max(self._dt, 1e-6)
        sample_i = min(self.width - 2, max(2, 6))
        compute_upstream_p_ref_kernel(
            self._p_bufs[self._p_idx],
            self._obs_nd,
            self.height,
            self.depth,
            sample_i,
            0,
            inv_dt,
            self._p_ref_nd,
        )
        sample_surface_scalar_3d_kernel(
            self._surf_verts_nd,
            self._surf_norms_nd,
            self._ux_bufs[self._vel_idx],
            self._uy_bufs[self._vel_idx],
            self._uz_bufs[self._vel_idx],
            self._p_bufs[self._p_idx],
            self._obs_nd,
            self.width,
            self.height,
            self.depth,
            self._surf_n_verts,
            0,
            inv_dt,
            self._p_ref_nd,
            self._u_inlet,
            mode_id,
            min_v,
            inv_span,
            self._surf_q_nd,
        )
        ti.sync()
        return self._surf_q_nd.to_numpy().astype(np.uint8), min_v, max_v

    def get_particles(self) -> np.ndarray:
        return self._particles_nd.to_numpy().astype(np.float32, copy=False)

    def get_streamlines(
        self,
        *,
        n_rows: int = 6,
        n_cols: int = 6,
        max_steps: int = 96,
        step_len: float = 1.25,
    ) -> list[np.ndarray]:
        nr = max(2, min(12, int(n_rows)))
        nc = max(2, min(12, int(n_cols)))
        ms = max(8, min(200, int(max_steps)))
        n_lines = nr * nc
        if self._stream_cache_key != (n_lines, ms) or self._stream_lines_nd is None:
            self._stream_lines_nd = ti.ndarray(dtype=ti.f32, shape=(n_lines, ms, 4))
            self._stream_len_nd = ti.ndarray(dtype=ti.i32, shape=(n_lines,))
            self._stream_cache_key = (n_lines, ms)

        compute_streamlines_3d_kernel(
            self._ux_bufs[self._vel_idx],
            self._uy_bufs[self._vel_idx],
            self._uz_bufs[self._vel_idx],
            self._obs_nd,
            self._stream_lines_nd,
            self._stream_len_nd,
            self.width,
            self.height,
            self.depth,
            nr,
            nc,
            ms,
            float(step_len),
        )
        ti.sync()
        lines_np = self._stream_lines_nd.to_numpy()
        lengths_np = self._stream_len_nd.to_numpy()
        return [
            lines_np[idx, : int(lengths_np[idx])].astype(np.float32, copy=False)
            for idx in range(n_lines)
            if int(lengths_np[idx]) >= 2
        ]

    def get_metrics(self) -> dict[str, Any]:
        # Recompute post-projection divergence on demand for accurate telemetry
        _sf3d_divergence_kernel(
            self._ux_bufs[self._vel_idx],
            self._uy_bufs[self._vel_idx],
            self._uz_bufs[self._vel_idx],
            self._div_nd,
            self._obs_nd,
            self.width,
            self.height,
            self.depth,
        )
        _sf3d_stats_and_forces_kernel(
            self._ux_bufs[self._vel_idx],
            self._uy_bufs[self._vel_idx],
            self._uz_bufs[self._vel_idx],
            self._ux_prev_nd,
            self._uy_prev_nd,
            self._uz_prev_nd,
            self._p_bufs[self._p_idx],
            self._div_nd,
            self._obs_nd,
            self.width,
            self.height,
            self.depth,
            self._stats_nd,
        )
        ti.sync()
        inv_dt = 1.0 / max(self._dt, 1e-6)
        stats_np = self._stats_nd.to_numpy()
        max_u = float(stats_np[:, 0].max()) if stats_np.size else 0.0
        max_div = float(stats_np[:, 1].max()) if stats_np.size else 0.0
        # Convert pressure impulse phi = p * dt back to true physical pressure force (fixes 2.22x bias)
        fx_lat = (float(stats_np[:, 2].sum()) * inv_dt) if stats_np.size else 0.0
        fy_lat = (float(stats_np[:, 3].sum()) * inv_dt) if stats_np.size else 0.0
        fz_lat = (float(stats_np[:, 4].sum()) * inv_dt) if stats_np.size else 0.0
        sum_diff2 = max(0.0, float(stats_np[:, 5].sum())) if stats_np.size else 0.0
        sum_u2 = max(0.0, float(stats_np[:, 6].sum())) if stats_np.size else 0.0

        if not math.isfinite(max_u):
            max_u = 0.0
        if not math.isfinite(max_div):
            max_div = 0.0

        residual = math.sqrt(sum_diff2) / (
            math.sqrt(sum_u2) * max(1, self._last_substeps) + 1e-8
        )
        if not math.isfinite(residual):
            residual = 0.0

        q_ref = 0.5 * (self._u_inlet**2) * max(self._ref_area, 1.0)
        if self._solid_cells > 0 and q_ref > 1e-10:
            cd = fx_lat / q_ref
            cl = fy_lat / q_ref
            cs = fz_lat / q_ref
            l_over_d = cl / cd if abs(cd) > 1e-3 else 0.0
        else:
            cd, cl, cs, l_over_d = 0.0, 0.0, 0.0, 0.0

        reynolds = (self._u_inlet * self._char_length) / max(self._viscosity, 0.005)
        return {
            "reynolds": round(reynolds, 1),
            "max_speed": round(max_u, 4),
            "max_div": round(max_div, 5),
            "fx_lat": round(fx_lat, 6),
            "fy_lat": round(fy_lat, 6),
            "fz_lat": round(fz_lat, 6),
            "cd": round(cd, 4),
            "cl": round(cl, 4),
            "cs": round(cs, 4),
            "l_over_d": round(l_over_d, 3),
            "residual": float(f"{residual:.3e}"),
            "solid_cells": self._solid_cells,
            "char_length": round(self._char_length, 1),
            "ref_area": round(self._ref_area, 1),
            "frontal_area": round(self._frontal_area, 1),
            "cells": self.width * self.height * self.depth,
            "slice_axis": self._slice_axis,
            "slice_index": self._slice_index(),
        }

    def probe(self, x: int, y: int) -> dict[str, Any]:
        ax = self._slice_axis
        s_idx = self._slice_index()
        if ax == "xz":
            i = int(np.clip(x, 0, self.width - 1))
            j = s_idx
            k = int(np.clip(self.depth - 1 - y, 0, self.depth - 1))
        elif ax == "yz":
            i = s_idx
            j = int(np.clip(self.height - 1 - y, 0, self.height - 1))
            k = int(np.clip(x, 0, self.depth - 1))
        else:
            i = int(np.clip(x, 0, self.width - 1))
            j = int(np.clip(self.height - 1 - y, 0, self.height - 1))
            k = s_idx

        is_solid = bool(self._obstacle_3d[i, j, k])
        ux_b = self._ux_bufs[self._vel_idx]
        uy_b = self._uy_bufs[self._vel_idx]
        uz_b = self._uz_bufs[self._vel_idx]
        ux = float(ux_b[i, j, k])
        uy = float(uy_b[i, j, k])
        uz = float(uz_b[i, j, k])
        pressure = float(self._p_bufs[self._p_idx][i, j, k]) / max(self._dt, 1e-6)
        speed = math.sqrt(ux * ux + uy * uy + uz * uz)

        vort = 0.0
        if not is_solid and 0 < i < self.width - 1 and 0 < j < self.height - 1 and 0 < k < self.depth - 1:
            if ax == "xz":
                vort = 0.5 * (float(ux_b[i, j, k + 1]) - float(ux_b[i, j, k - 1])) - 0.5 * (
                    float(uz_b[i + 1, j, k]) - float(uz_b[i - 1, j, k])
                )
            elif ax == "yz":
                vort = 0.5 * (float(uz_b[i, j + 1, k]) - float(uz_b[i, j - 1, k])) - 0.5 * (
                    float(uy_b[i, j, k + 1]) - float(uy_b[i, j, k - 1])
                )
            else:
                vort = 0.5 * (float(uy_b[i + 1, j, k]) - float(uy_b[i - 1, j, k])) - 0.5 * (
                    float(ux_b[i, j + 1, k]) - float(ux_b[i, j - 1, k])
                )

        return {
            "x": i,
            "y": j,
            "z": k,
            "is_solid": is_solid,
            "ux": round(ux, 4),
            "uy": round(uy, 4),
            "uz": round(uz, 4),
            "speed": round(speed, 4),
            "vorticity": round(vort, 5),
            "pressure": round(pressure, 5),
        }
