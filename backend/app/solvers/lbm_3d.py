"""3D Lattice Boltzmann (D3Q19 + Traceless Regularized MRT + Smagorinsky LES) on Taichi GPU.

Features:
- Fused pull-streaming + half-way bounce-back + 3D Momentum Exchange (Fx, Fy, Fz -> Cd, Cl, Cs)
- Traceless Regularized MRT collision (omega_bulk = omega_ghost = 1.0) + local Smagorinsky LES
- Atomic-free per-X-slab GPU stats & residual reduction (zero Metal CAS contention)
- On-GPU 2D orthogonal slices (XY, XZ, YZ), Q-criterion, tracer particles, and RK2 streamlines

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
    advect_particles_3d_kernel,
    compute_streamlines_3d_kernel,
    compute_upstream_p_ref_kernel,
    extract_slice_3d_kernel,
    extract_volume_3d_kernel,
    init_particles_3d_kernel,
    sample_surface_scalar_3d_kernel,
)

# Standard D3Q19 discrete velocities (19 directions)
_CX = (0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0)
_CY = (0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1)
_CZ = (0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1)
_W = (
    1.0 / 3.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 18.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
)
_OPP = (0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17)
_REFL_Y = (0, 1, 2, 4, 3, 5, 6, 9, 10, 7, 8, 11, 12, 13, 14, 18, 17, 16, 15)
_REFL_Z = (0, 1, 2, 3, 4, 6, 5, 7, 8, 9, 10, 13, 14, 11, 12, 17, 18, 15, 16)

_INLET_PAIRS = ((1, 2), (7, 8), (9, 10), (11, 12), (13, 14))
_OUTLET_PAIRS = ((2, 1), (8, 7), (10, 9), (12, 11), (14, 13))

_SQRT2_18 = 18.0 * 1.4142135623730951


@ti.func
def _feq_3d(
    w: ti.f32,
    cx: ti.f32,
    cy: ti.f32,
    cz: ti.f32,
    rho: ti.f32,
    ux: ti.f32,
    uy: ti.f32,
    uz: ti.f32,
) -> ti.f32:
    cu = cx * ux + cy * uy + cz * uz
    u2 = ux * ux + uy * uy + uz * uz
    return w * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)


@ti.kernel
def _init_lbm_3d_kernel(
    f0: ti.types.ndarray(dtype=ti.f32, ndim=4),
    f1: ti.types.ndarray(dtype=ti.f32, ndim=4),
    rho_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    ux_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    nu_t_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs_buf: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    u_in: ti.f32,
):
    for i, j, k in rho_buf:
        if obs_buf[i, j, k] != 0:
            rho_buf[i, j, k] = 1.0
            ux_buf[i, j, k] = 0.0
            uy_buf[i, j, k] = 0.0
            uz_buf[i, j, k] = 0.0
            nu_t_buf[i, j, k] = 0.0
            for q in ti.static(range(19)):
                eq = _feq_3d(
                    _W[q],
                    ti.cast(_CX[q], ti.f32),
                    ti.cast(_CY[q], ti.f32),
                    ti.cast(_CZ[q], ti.f32),
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                )
                f0[q, i, j, k] = eq
                f1[q, i, j, k] = eq
        else:
            # Subtle zero-net-momentum 3D wake seed far downstream breaks symmetry lock at high Re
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
            rho_buf[i, j, k] = 1.0
            ux_buf[i, j, k] = u_in
            uy_buf[i, j, k] = uy0
            uz_buf[i, j, k] = uz0
            nu_t_buf[i, j, k] = 0.0
            for q in ti.static(range(19)):
                eq = _feq_3d(
                    _W[q],
                    ti.cast(_CX[q], ti.f32),
                    ti.cast(_CY[q], ti.f32),
                    ti.cast(_CZ[q], ti.f32),
                    1.0,
                    u_in,
                    uy0,
                    uz0,
                )
                f0[q, i, j, k] = eq
                f1[q, i, j, k] = eq


@ti.kernel
def _zero_force_slab_kernel(force_slab: ti.types.ndarray(dtype=ti.f32, ndim=2), nx: ti.i32):
    for i in range(nx):
        force_slab[i, 0] = 0.0
        force_slab[i, 1] = 0.0
        force_slab[i, 2] = 0.0


@ti.kernel
def _lbm_d3q19_step_kernel(
    f_src: ti.types.ndarray(dtype=ti.f32, ndim=4),
    f_dst: ti.types.ndarray(dtype=ti.f32, ndim=4),
    rho_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    ux_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    nu_t_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs_buf: ti.types.ndarray(dtype=ti.i32, ndim=3),
    force_slab: ti.types.ndarray(dtype=ti.f32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    tau0: ti.f32,
    smagorinsky_cs: ti.f32,
    u_in: ti.f32,
):
    """Fused D3Q19 pull-stream + bounce-back + 3D MEM + free-slip + Traceless RLBM/LES."""
    cs2 = smagorinsky_cs * smagorinsky_cs
    use_les = smagorinsky_cs > 1e-6

    for i, j, k in rho_buf:
        if obs_buf[i, j, k] != 0:
            rho_buf[i, j, k] = 1.0
            ux_buf[i, j, k] = 0.0
            uy_buf[i, j, k] = 0.0
            uz_buf[i, j, k] = 0.0
            nu_t_buf[i, j, k] = 0.0
            continue

        # 1. Pull-stream with free-slip Y/Z walls and half-way bounce-back on solids
        loc = ti.Vector.zero(ti.f32, 19)
        local_fx = 0.0
        local_fy = 0.0
        local_fz = 0.0
        hit_solid = 0

        for q in ti.static(range(19)):
            si = i - _CX[q]
            sj = j - _CY[q]
            sk = k - _CZ[q]
            hit_y = sj < 0 or sj >= ny
            hit_z = sk < 0 or sk >= nz
            wall_reflected = 0
            rq = q

            if hit_y and hit_z:
                sj = j
                sk = k
                rq = _REFL_Z[_REFL_Y[q]]
                wall_reflected = 1
            elif hit_y:
                sj = j
                rq = _REFL_Y[q]
                wall_reflected = 1
            elif hit_z:
                sk = k
                rq = _REFL_Z[q]
                wall_reflected = 1

            if si < 0 or si >= nx:
                loc[q] = f_src[rq, i, j, k]
            else:
                if obs_buf[si, sj, sk] != 0:
                    f_bb = f_src[_OPP[q], i, j, k]
                    loc[q] = f_bb
                    if wall_reflected == 0:
                        local_fx += -2.0 * ti.cast(_CX[q], ti.f32) * f_bb
                        local_fy += -2.0 * ti.cast(_CY[q], ti.f32) * f_bb
                        local_fz += -2.0 * ti.cast(_CZ[q], ti.f32) * f_bb
                        hit_solid = 1
                else:
                    loc[q] = f_src[rq, si, sj, sk]

        if hit_solid != 0:
            ti.atomic_add(force_slab[i, 0], local_fx)
            ti.atomic_add(force_slab[i, 1], local_fy)
            ti.atomic_add(force_slab[i, 2], local_fz)

        # 2. Inlet (i == 0) & Outlet (i == nx - 1) boundary conditions
        if i == 0:
            if j == 0 or j == ny - 1 or k == 0 or k == nz - 1:
                for q in ti.static(range(19)):
                    loc[q] = _feq_3d(
                        _W[q],
                        ti.cast(_CX[q], ti.f32),
                        ti.cast(_CY[q], ti.f32),
                        ti.cast(_CZ[q], ti.f32),
                        1.0,
                        u_in,
                        0.0,
                        0.0,
                    )
            else:
                f_mid = (
                    loc[0]
                    + loc[3]
                    + loc[4]
                    + loc[5]
                    + loc[6]
                    + loc[15]
                    + loc[16]
                    + loc[17]
                    + loc[18]
                )
                f_minus = loc[2] + loc[8] + loc[10] + loc[12] + loc[14]
                rho_in = ti.min(1.25, ti.max(0.75, (f_mid + 2.0 * f_minus) / (1.0 - u_in)))
                for q, oq in ti.static(_INLET_PAIRS):
                    feq_q = _feq_3d(
                        _W[q],
                        ti.cast(_CX[q], ti.f32),
                        ti.cast(_CY[q], ti.f32),
                        ti.cast(_CZ[q], ti.f32),
                        rho_in,
                        u_in,
                        0.0,
                        0.0,
                    )
                    feq_oq = _feq_3d(
                        _W[oq],
                        ti.cast(_CX[oq], ti.f32),
                        ti.cast(_CY[oq], ti.f32),
                        ti.cast(_CZ[oq], ti.f32),
                        rho_in,
                        u_in,
                        0.0,
                        0.0,
                    )
                    loc[q] = feq_q + (loc[oq] - feq_oq)
        elif i == nx - 1:
            # Compute race-free neighbor velocity from read-only f_src[:, nx - 2, j, k]
            nb_r = 0.0
            nb_mx = 0.0
            nb_my = 0.0
            nb_mz = 0.0
            for q in ti.static(range(19)):
                fq_nb = f_src[q, nx - 2, j, k]
                nb_r += fq_nb
                nb_mx += ti.cast(_CX[q], ti.f32) * fq_nb
                nb_my += ti.cast(_CY[q], ti.f32) * fq_nb
                nb_mz += ti.cast(_CZ[q], ti.f32) * fq_nb
            nb_inv = 1.0 / ti.max(0.5, nb_r)
            uy_out = ti.min(0.18, ti.max(-0.18, nb_my * nb_inv))
            uz_out = ti.min(0.18, ti.max(-0.18, nb_mz * nb_inv))
            if j == 0 or j == ny - 1 or k == 0 or k == nz - 1:
                ux_edge = ti.min(0.24, ti.max(-0.08, nb_mx * nb_inv))
                for q in ti.static(range(19)):
                    loc[q] = _feq_3d(
                        _W[q],
                        ti.cast(_CX[q], ti.f32),
                        ti.cast(_CY[q], ti.f32),
                        ti.cast(_CZ[q], ti.f32),
                        1.0,
                        ux_edge,
                        0.0,
                        0.0,
                    )
            else:
                f_mid = (
                    loc[0]
                    + loc[3]
                    + loc[4]
                    + loc[5]
                    + loc[6]
                    + loc[15]
                    + loc[16]
                    + loc[17]
                    + loc[18]
                )
                f_plus = loc[1] + loc[7] + loc[9] + loc[11] + loc[13]
                ux_out = ti.min(0.26, ti.max(-0.10, -1.0 + f_mid + 2.0 * f_plus))
                for q, oq in ti.static(_OUTLET_PAIRS):
                    feq_q = _feq_3d(
                        _W[q],
                        ti.cast(_CX[q], ti.f32),
                        ti.cast(_CY[q], ti.f32),
                        ti.cast(_CZ[q], ti.f32),
                        1.0,
                        ux_out,
                        uy_out,
                        uz_out,
                    )
                    feq_oq = _feq_3d(
                        _W[oq],
                        ti.cast(_CX[oq], ti.f32),
                        ti.cast(_CY[oq], ti.f32),
                        ti.cast(_CZ[oq], ti.f32),
                        1.0,
                        ux_out,
                        uy_out,
                        uz_out,
                    )
                    loc[q] = feq_q + (loc[oq] - feq_oq)

        # 3. Macroscopic density and velocity
        rho = 0.0
        mx = 0.0
        my = 0.0
        mz = 0.0
        for q in ti.static(range(19)):
            fq = loc[q]
            rho += fq
            mx += ti.cast(_CX[q], ti.f32) * fq
            my += ti.cast(_CY[q], ti.f32) * fq
            mz += ti.cast(_CZ[q], ti.f32) * fq

        rho_safe = ti.min(1.5, ti.max(0.5, rho))
        inv_rho = 1.0 / rho_safe
        ux = mx * inv_rho
        uy = my * inv_rho
        uz = mz * inv_rho

        speed2 = ux * ux + uy * uy + uz * uz
        max_u = 0.25
        if speed2 > max_u * max_u:
            sc = max_u / ti.sqrt(speed2)
            ux *= sc
            uy *= sc
            uz *= sc

        rho_buf[i, j, k] = rho_safe
        ux_buf[i, j, k] = ux
        uy_buf[i, j, k] = uy
        uz_buf[i, j, k] = uz

        # 4. Equilibrium & 6-component non-equilibrium stress tensor
        feq_vec = ti.Vector.zero(ti.f32, 19)
        pi_xx = 0.0
        pi_yy = 0.0
        pi_zz = 0.0
        pi_xy = 0.0
        pi_xz = 0.0
        pi_yz = 0.0
        for q in ti.static(range(19)):
            cx_f = ti.cast(_CX[q], ti.f32)
            cy_f = ti.cast(_CY[q], ti.f32)
            cz_f = ti.cast(_CZ[q], ti.f32)
            feq_q = _feq_3d(_W[q], cx_f, cy_f, cz_f, rho_safe, ux, uy, uz)
            feq_vec[q] = feq_q
            f_neq = loc[q] - feq_q
            pi_xx += cx_f * cx_f * f_neq
            pi_yy += cy_f * cy_f * f_neq
            pi_zz += cz_f * cz_f * f_neq
            pi_xy += cx_f * cy_f * f_neq
            pi_xz += cx_f * cz_f * f_neq
            pi_yz += cy_f * cz_f * f_neq

        # Traceless deviatoric stress tensor (eliminates acoustic bulk-mode oscillation)
        tr_3 = (pi_xx + pi_yy + pi_zz) / 3.0
        d_xx = pi_xx - tr_3
        d_yy = pi_yy - tr_3
        d_zz = pi_zz - tr_3

        tau_eff = tau0
        if use_les:
            pi_mag = ti.sqrt(
                d_xx * d_xx
                + d_yy * d_yy
                + d_zz * d_zz
                + 2.0 * (pi_xy * pi_xy + pi_xz * pi_xz + pi_yz * pi_yz)
            )
            tau_eff = 0.5 * (tau0 + ti.sqrt(tau0 * tau0 + _SQRT2_18 * cs2 * pi_mag * inv_rho))
            tau_eff = ti.max(0.504, tau_eff)
            nu_t_buf[i, j, k] = (tau_eff - tau0) / 3.0
        else:
            nu_t_buf[i, j, k] = 0.0

        eff_omega = 1.0 / tau_eff
        # Inlet & outlet acoustic sponge layers
        if i <= 4:
            sp = ti.cast(5 - i, ti.f32) / 5.0
            eff_omega = eff_omega * (1.0 - 0.50 * sp) + 1.0 * (0.50 * sp)
        elif i >= nx - 5:
            sp = ti.cast(i - (nx - 6), ti.f32) / 5.0
            eff_omega = eff_omega * (1.0 - 0.50 * sp) + 1.0 * (0.50 * sp)

        # 5. Traceless Regularized MRT collision (omega_bulk = omega_ghost = 1.0)
        one_minus_w = 1.0 - eff_omega
        for q in ti.static(range(19)):
            cx_f = ti.cast(_CX[q], ti.f32)
            cy_f = ti.cast(_CY[q], ti.f32)
            cz_f = ti.cast(_CZ[q], ti.f32)
            f1_shear = (
                4.5
                * _W[q]
                * (
                    cx_f * cx_f * d_xx
                    + cy_f * cy_f * d_yy
                    + cz_f * cz_f * d_zz
                    + 2.0 * (cx_f * cy_f * pi_xy + cx_f * cz_f * pi_xz + cy_f * cz_f * pi_yz)
                )
            )
            f_dst[q, i, j, k] = feq_vec[q] + one_minus_w * f1_shear


@ti.kernel
def _compute_lbm_3d_stats_kernel(
    ux_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    ux_prev: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy_prev: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz_prev: ti.types.ndarray(dtype=ti.f32, ndim=3),
    nu_t_buf: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs_buf: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    slab_stats: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    """Atomic-free per-X-slab reduction (avoids Apple Metal f32 CAS spin-loops)."""
    for i in range(nx):
        max_u = 0.0
        max_nut = 0.0
        sum_d2 = 0.0
        sum_u2 = 0.0
        for j in range(ny):
            for k in range(nz):
                if obs_buf[i, j, k] == 0:
                    ux = ux_buf[i, j, k]
                    uy = uy_buf[i, j, k]
                    uz = uz_buf[i, j, k]
                    u2 = ux * ux + uy * uy + uz * uz
                    s = ti.sqrt(u2)
                    dux = ux - ux_prev[i, j, k]
                    duy = uy - uy_prev[i, j, k]
                    duz = uz - uz_prev[i, j, k]
                    if s > max_u:
                        max_u = s
                    nut = nu_t_buf[i, j, k]
                    if nut > max_nut:
                        max_nut = nut
                    sum_d2 += dux * dux + duy * duy + duz * duz
                    sum_u2 += u2
        slab_stats[i, 0] = max_u
        slab_stats[i, 1] = max_nut
        slab_stats[i, 2] = sum_d2
        slab_stats[i, 3] = sum_u2


class Lbm3DSolver(BaseSolver):
    """3D Lattice Boltzmann (D3Q19 + Traceless MRT + Smagorinsky LES) on Taichi GPU."""

    name = "lbm_3d"
    label = "3D LBM (D3Q19 + LES)"
    description = (
        "Трёхмерный метод решёточных уравнений Больцмана D3Q19 с регуляризованным "
        "оператором столкновений и моделью турбулентности Смагоринского (LES) на GPU. "
        "Считает 3D-силы (Cd, Cl, Cs), ортогональные срезы XY/XZ/YZ, частицы и линии тока."
    )
    dimension = 3
    supports_brush = False
    supports_presets = True
    is_steady = False
    default_substeps = 4

    supported_fields = (
        FieldSpec(
            name="vorticity",
            field_id=FIELD_IDS["vorticity"],
            label="Завихрённость ω⊥",
            units="1/ts",
            default_colormap="rdbu",
            diverging=True,
        ),
        FieldSpec(
            name="speed",
            field_id=FIELD_IDS["speed"],
            label="Скорость |V|",
            units="lu/ts",
            default_colormap="turbo",
            diverging=False,
        ),
        FieldSpec(
            name="pressure",
            field_id=FIELD_IDS["pressure"],
            label="Давление Δp",
            units="lu",
            default_colormap="rdbu",
            diverging=True,
        ),
        FieldSpec(
            name="q_criterion",
            field_id=FIELD_IDS["q_criterion"],
            label="Q-критерий вихрей",
            units="1/ts²",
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
        u_inlet: float = 0.08,
        viscosity: float = 0.006,
        smagorinsky_cs: float = 0.16,
        n_particles: int = 1536,
    ) -> None:
        d = int(depth) if depth is not None else int(height)
        super().__init__(width, height)
        self.depth = max(24, min(128, d))
        self._u_inlet = float(u_inlet)
        self._viscosity = float(viscosity)
        self._smagorinsky_cs = float(smagorinsky_cs)
        self._n_particles = max(128, min(8192, int(n_particles)))

        self._slice_axis: str = "xy"  # "xy" | "xz" | "yz"
        self._slice_pos: float = 0.50

        self._preset_cfg = Preset3DConfig(preset="sphere", size_ratio=0.32)
        self._obstacle_3d = np.zeros((self.width, self.height, self.depth), dtype=np.uint8)
        self._solid_cells = 0
        self._char_length = 16.0
        self._ref_area = 200.0
        self._frontal_area = 200.0

        self._last_fx_lat = 0.0
        self._last_fy_lat = 0.0
        self._last_fz_lat = 0.0
        self._last_residual = 1.0
        self._last_substeps = 1

        self._allocate_buffers(self.width, self.height, self.depth)
        self.apply_preset_3d(self._preset_cfg, reset_flow=True)

    def _allocate_buffers(self, nx: int, ny: int, nz: int) -> None:
        self.width = nx
        self.height = ny
        self.depth = nz

        self._f_bufs = [
            ti.ndarray(dtype=ti.f32, shape=(19, nx, ny, nz)),
            ti.ndarray(dtype=ti.f32, shape=(19, nx, ny, nz)),
        ]
        self._rho_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._ux_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._uy_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._uz_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._ux_prev_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._uy_prev_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._uz_prev_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._nu_t_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny, nz))
        self._obs_nd = ti.ndarray(dtype=ti.i32, shape=(nx, ny, nz))

        # Pre-allocated 2D slice buffers for all 3 orthogonal planes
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

        self._stats_nd = ti.ndarray(dtype=ti.f32, shape=(nx, 4))
        self._force_slab_nd = ti.ndarray(dtype=ti.f32, shape=(nx, 3))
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

        self._f_idx = 0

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
        self._f_idx = 0
        _init_lbm_3d_kernel(
            self._f_bufs[0],
            self._f_bufs[1],
            self._rho_nd,
            self._ux_nd,
            self._uy_nd,
            self._uz_nd,
            self._nu_t_nd,
            self._obs_nd,
            self.width,
            self.height,
            self.depth,
            self._u_inlet,
        )
        self._ux_prev_nd.copy_from(self._ux_nd)
        self._uy_prev_nd.copy_from(self._uy_nd)
        self._uz_prev_nd.copy_from(self._uz_nd)
        init_particles_3d_kernel(
            self._particles_nd,
            self.width,
            self.height,
            self.depth,
            self._n_particles,
        )
        self._last_fx_lat = 0.0
        self._last_fy_lat = 0.0
        self._last_fz_lat = 0.0
        self._last_residual = 1.0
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
        """Accept either a 3D (nx, ny, nz) voxel mask or ignore 2D masks gracefully."""
        arr = np.asarray(mask, dtype=np.uint8)
        if arr.ndim == 3:
            self.set_obstacle_3d(arr, reset_flow=True)

    def get_obstacle_mask(self) -> np.ndarray:
        """Return display-oriented 2D obstacle slice matching the active slice plane."""
        return extract_obstacle_slice_display(
            self._obstacle_3d,
            self._slice_axis,
            self._slice_index(),
        )

    def get_obstacle_volume(self) -> np.ndarray:
        """Return full 3D voxel obstacle volume (nx, ny, nz) uint8."""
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

    @property
    def tau(self) -> float:
        return 3.0 * self._viscosity + 0.5

    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        if "u_inlet" in params:
            self._u_inlet = float(np.clip(float(params["u_inlet"]), 0.02, 0.12))
        if "viscosity" in params:
            self._viscosity = float(np.clip(float(params["viscosity"]), 0.0020, 0.08))
        if "smagorinsky_cs" in params:
            self._smagorinsky_cs = float(np.clip(float(params["smagorinsky_cs"]), 0.0, 0.35))
        if "slice_axis" in params:
            ax = str(params["slice_axis"]).lower()
            if ax in SLICE_AXIS_TO_ID:
                self._slice_axis = ax
        if "slice_pos" in params:
            self._slice_pos = float(np.clip(float(params["slice_pos"]), 0.0, 1.0))
        return self.get_params()

    def get_params(self) -> dict[str, Any]:
        return {
            "u_inlet": round(self._u_inlet, 4),
            "viscosity": round(self._viscosity, 5),
            "smagorinsky_cs": round(self._smagorinsky_cs, 3),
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

    def step(self, substeps: int = 4) -> float:
        substeps = max(1, min(20, int(substeps)))
        tau0 = self.tau
        cs = self._smagorinsky_cs

        t0 = time.perf_counter()
        self._ux_prev_nd.copy_from(self._ux_nd)
        self._uy_prev_nd.copy_from(self._uy_nd)
        self._uz_prev_nd.copy_from(self._uz_nd)
        _zero_force_slab_kernel(self._force_slab_nd, self.width)

        for _ in range(substeps):
            src = self._f_bufs[self._f_idx]
            dst = self._f_bufs[1 - self._f_idx]
            _lbm_d3q19_step_kernel(
                src,
                dst,
                self._rho_nd,
                self._ux_nd,
                self._uy_nd,
                self._uz_nd,
                self._nu_t_nd,
                self._obs_nd,
                self._force_slab_nd,
                self.width,
                self.height,
                self.depth,
                tau0,
                cs,
                self._u_inlet,
            )
            self._f_idx = 1 - self._f_idx
            self.step_count += 1

        # Advect 3D tracer particles on GPU
        advect_particles_3d_kernel(
            self._particles_nd,
            self._ux_nd,
            self._uy_nd,
            self._uz_nd,
            self._obs_nd,
            self.width,
            self.height,
            self.depth,
            self._n_particles,
            float(substeps) * 1.5,
            self.step_count,
        )

        ti.sync()
        slab_np = self._force_slab_nd.to_numpy()
        self._last_fx_lat = float(slab_np[:, 0].sum()) / float(substeps)
        self._last_fy_lat = float(slab_np[:, 1].sum()) / float(substeps)
        self._last_fz_lat = float(slab_np[:, 2].sum()) / float(substeps)
        self._last_substeps = substeps
        return (time.perf_counter() - t0) * 1000.0

    def _field_spec_and_bounds(self, field_name: str) -> tuple[FieldSpec, float, float]:
        u = max(0.02, self._u_inlet)
        if field_name == "vorticity":
            spec = self.supported_fields[0]
            vmax = max(0.008, 0.32 * u)
            return spec, -vmax, vmax
        if field_name == "pressure":
            spec = self.supported_fields[2]
            pmax = max(0.002, 1.25 * u * u)
            return spec, -pmax, pmax
        if field_name == "q_criterion":
            spec = self.supported_fields[3]
            qmax = max(1e-4, 0.04 * u * u)
            return spec, 0.0, qmax
        spec = self.supported_fields[1]
        return spec, 0.0, max(0.04, 1.65 * u)

    def get_slice(
        self,
        field_name: str,
        *,
        axis: str | None = None,
        pos: float | None = None,
        as_float32: bool = False,
    ) -> FieldData:
        """Extract any orthogonal 2D slice (XY, XZ, YZ) directly on GPU."""
        ax = (axis or self._slice_axis).lower()
        if ax not in SLICE_AXIS_TO_ID:
            ax = "xy"
        slice_idx = self._slice_index(ax, pos)
        spec, min_val, max_val = self._field_spec_and_bounds(field_name)
        inv_span = 1.0 / max(max_val - min_val, 1e-8)

        out_f32 = self._slice_f32[ax]
        out_q = self._slice_q[ax]
        extract_slice_3d_kernel(
            self._ux_nd,
            self._uy_nd,
            self._uz_nd,
            self._rho_nd,
            self._obs_nd,
            out_f32,
            out_q,
            self.width,
            self.height,
            self.depth,
            SLICE_AXIS_TO_ID[ax],
            slice_idx,
            spec.field_id,
            1,
            1.0,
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
        """Extract full 3D float32 volume (nx, ny, nz) on demand for VTK / isosurfaces."""
        spec, _, _ = self._field_spec_and_bounds(field_name)
        if self._vol_nd is None:
            self._vol_nd = ti.ndarray(dtype=ti.f32, shape=(self.width, self.height, self.depth))
        extract_volume_3d_kernel(
            self._ux_nd,
            self._uy_nd,
            self._uz_nd,
            self._rho_nd,
            self._obs_nd,
            self._vol_nd,
            self.width,
            self.height,
            self.depth,
            spec.field_id,
            1,
            1.0,
        )
        ti.sync()
        return self._vol_nd.to_numpy().astype(np.float32, copy=False)

    def set_display_mesh(self, positions_centered: np.ndarray, normals: np.ndarray) -> None:
        """Upload smooth CAD display mesh vertices/normals to GPU for live surface Cp sampling."""
        pos = np.asarray(positions_centered, dtype=np.float32)
        nrm = np.asarray(normals, dtype=np.float32)
        n = int(pos.shape[0]) if pos.ndim == 2 and pos.shape[1] == 3 else 0
        if n == 0 or nrm.shape != (n, 3):
            self._surf_n_verts = 0
            return
        # Convert centered Three.js coords back to [0..nx, 0..ny, 0..nz] tunnel coords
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
        """Sample live surface Cp or near-wall speed on every CAD mesh vertex on GPU."""
        if self._surf_n_verts <= 0 or self._surf_verts_nd is None:
            return None
        mode_id = 1 if mode == "speed" else 0
        if mode_id == 0:
            min_v, max_v = -1.6, 1.2
        else:
            min_v, max_v = 0.0, 1.65
        inv_span = 1.0 / (max_v - min_v)
        sample_i = min(self.width - 2, max(2, 6))
        compute_upstream_p_ref_kernel(
            self._rho_nd,
            self._obs_nd,
            self.height,
            self.depth,
            sample_i,
            1,
            1.0,
            self._p_ref_nd,
        )
        sample_surface_scalar_3d_kernel(
            self._surf_verts_nd,
            self._surf_norms_nd,
            self._ux_nd,
            self._uy_nd,
            self._uz_nd,
            self._rho_nd,
            self._obs_nd,
            self.width,
            self.height,
            self.depth,
            self._surf_n_verts,
            1,
            1.0,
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
        """Return GPU-advected 3D tracer particles array of shape (N, 4) -> (x, y, z, speed)."""
        return self._particles_nd.to_numpy().astype(np.float32, copy=False)

    def get_streamlines(
        self,
        *,
        n_rows: int = 6,
        n_cols: int = 6,
        max_steps: int = 96,
        step_len: float = 1.25,
    ) -> list[np.ndarray]:
        """Integrate 3D streamlines from an upstream YZ rake on GPU (reuses cached buffers)."""
        nr = max(2, min(12, int(n_rows)))
        nc = max(2, min(12, int(n_cols)))
        ms = max(8, min(200, int(max_steps)))
        n_lines = nr * nc
        if self._stream_cache_key != (n_lines, ms) or self._stream_lines_nd is None:
            self._stream_lines_nd = ti.ndarray(dtype=ti.f32, shape=(n_lines, ms, 4))
            self._stream_len_nd = ti.ndarray(dtype=ti.i32, shape=(n_lines,))
            self._stream_cache_key = (n_lines, ms)

        compute_streamlines_3d_kernel(
            self._ux_nd,
            self._uy_nd,
            self._uz_nd,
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
        _compute_lbm_3d_stats_kernel(
            self._ux_nd,
            self._uy_nd,
            self._uz_nd,
            self._ux_prev_nd,
            self._uy_prev_nd,
            self._uz_prev_nd,
            self._nu_t_nd,
            self._obs_nd,
            self.width,
            self.height,
            self.depth,
            self._stats_nd,
        )
        ti.sync()
        stats_np = self._stats_nd.to_numpy()
        max_u = float(stats_np[:, 0].max()) if stats_np.size else 0.0
        max_nu_t = float(stats_np[:, 1].max()) if stats_np.size else 0.0
        sum_diff2 = max(0.0, float(stats_np[:, 2].sum())) if stats_np.size else 0.0
        sum_u2 = max(0.0, float(stats_np[:, 3].sum())) if stats_np.size else 0.0

        if not math.isfinite(max_u):
            max_u = 0.0
        if not math.isfinite(max_nu_t):
            max_nu_t = 0.0

        residual = math.sqrt(sum_diff2) / (
            math.sqrt(sum_u2) * max(1, self._last_substeps) + 1e-8
        )
        if not math.isfinite(residual):
            residual = 0.0
        self._last_residual = residual

        # 3D aerodynamic force coefficients: C = F / (0.5 * rho * U^2 * A_ref)
        q_ref = 0.5 * (self._u_inlet**2) * max(self._ref_area, 1.0)
        if self._solid_cells > 0 and q_ref > 1e-10:
            cd = self._last_fx_lat / q_ref
            cl = self._last_fy_lat / q_ref
            cs = self._last_fz_lat / q_ref
            l_over_d = cl / cd if abs(cd) > 1e-3 else 0.0
        else:
            cd, cl, cs, l_over_d = 0.0, 0.0, 0.0, 0.0

        reynolds = (self._u_inlet * self._char_length) / max(self._viscosity, 1e-6)
        mach_lat = self._u_inlet * math.sqrt(3.0)
        return {
            "reynolds": round(reynolds, 1),
            "tau": round(self.tau, 4),
            "mach_lattice": round(mach_lat, 3),
            "max_speed": round(max_u, 4),
            "max_nu_t": round(max_nu_t, 5),
            "fx_lat": round(self._last_fx_lat, 6),
            "fy_lat": round(self._last_fy_lat, 6),
            "fz_lat": round(self._last_fz_lat, 6),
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
        """Probe 3D quantities at display coordinates (col=x, row=y) on the active slice."""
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
        ux = float(self._ux_nd[i, j, k])
        uy = float(self._uy_nd[i, j, k])
        uz = float(self._uz_nd[i, j, k])
        rho = float(self._rho_nd[i, j, k])
        nu_t = float(self._nu_t_nd[i, j, k])
        speed = math.sqrt(ux * ux + uy * uy + uz * uz)
        pressure = (rho - 1.0) / 3.0

        vort = 0.0
        if not is_solid and 0 < i < self.width - 1 and 0 < j < self.height - 1 and 0 < k < self.depth - 1:
            if ax == "xz":
                vort = 0.5 * (
                    float(self._ux_nd[i, j, k + 1]) - float(self._ux_nd[i, j, k - 1])
                ) - 0.5 * (
                    float(self._uz_nd[i + 1, j, k]) - float(self._uz_nd[i - 1, j, k])
                )
            elif ax == "yz":
                vort = 0.5 * (
                    float(self._uz_nd[i, j + 1, k]) - float(self._uz_nd[i, j - 1, k])
                ) - 0.5 * (
                    float(self._uy_nd[i, j, k + 1]) - float(self._uy_nd[i, j, k - 1])
                )
            else:
                vort = 0.5 * (
                    float(self._uy_nd[i + 1, j, k]) - float(self._uy_nd[i - 1, j, k])
                ) - 0.5 * (
                    float(self._ux_nd[i, j + 1, k]) - float(self._ux_nd[i, j - 1, k])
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
            "nu_t": round(nu_t, 5),
        }
