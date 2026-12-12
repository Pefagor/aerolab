"""2D Lattice Boltzmann Method (D2Q9 BGK & Smagorinsky LES) solver on Taichi GPU.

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

# D2Q9 discrete velocity set (right-handed Cartesian: +x right, +y up)
_CX = (0, 1, 0, -1, 0, 1, -1, -1, 1)
_CY = (0, 0, 1, 0, -1, 1, 1, -1, -1)
_W = (
    4.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 9.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
    1.0 / 36.0,
)
_OPP = (0, 3, 4, 1, 2, 7, 8, 5, 6)
_REFL_Y = (0, 1, 4, 3, 2, 8, 7, 6, 5)
_SQRT2_18 = 18.0 * 1.41421356237


@ti.func
def _feq_scalar(w: ti.f32, cx: ti.f32, cy: ti.f32, rho: ti.f32, ux: ti.f32, uy: ti.f32) -> ti.f32:
    cu = cx * ux + cy * uy
    u2 = ux * ux + uy * uy
    return w * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)


@ti.kernel
def _init_lbm_kernel(
    f_a: ti.types.ndarray(dtype=ti.f32, ndim=3),
    f_b: ti.types.ndarray(dtype=ti.f32, ndim=3),
    rho_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ux_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    smoke_a: ti.types.ndarray(dtype=ti.f32, ndim=2),
    smoke_b: ti.types.ndarray(dtype=ti.f32, ndim=2),
    nu_t_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obstacle_buf: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    u_in: ti.f32,
):
    for i, j in rho_buf:
        nu_t_buf[i, j] = 0.0
        if obstacle_buf[i, j] != 0:
            rho_buf[i, j] = 1.0
            ux_buf[i, j] = 0.0
            uy_buf[i, j] = 0.0
            smoke_a[i, j] = 0.0
            smoke_b[i, j] = 0.0
            for q in ti.static(range(9)):
                val = _feq_scalar(
                    _W[q], ti.cast(_CX[q], ti.f32), ti.cast(_CY[q], ti.f32), 1.0, 0.0, 0.0
                )
                f_a[q, i, j] = val
                f_b[q, i, j] = val
        else:
            # Zero-net-momentum localized wake dipole: max on centerline, exact zero wall integral
            uy_seed = (
                0.025
                * u_in
                * ti.sin(12.5663706 * ti.cast(i, ti.f32) / ti.cast(nx, ti.f32))
                * ti.cos(6.2831853 * (ti.cast(j, ti.f32) / ti.cast(ny, ti.f32) - 0.5))
                if (nx // 4 <= i < nx // 2 and 0 < j < ny - 1)
                else 0.0
            )
            rho_buf[i, j] = 1.0
            ux_buf[i, j] = u_in
            uy_buf[i, j] = uy_seed
            smoke_a[i, j] = 0.0
            smoke_b[i, j] = 0.0
            for q in ti.static(range(9)):
                val = _feq_scalar(
                    _W[q],
                    ti.cast(_CX[q], ti.f32),
                    ti.cast(_CY[q], ti.f32),
                    1.0,
                    u_in,
                    uy_seed,
                )
                f_a[q, i, j] = val
                f_b[q, i, j] = val


@ti.kernel
def _reconcile_obstacle_kernel(
    f_cur: ti.types.ndarray(dtype=ti.f32, ndim=3),
    f_alt: ti.types.ndarray(dtype=ti.f32, ndim=3),
    rho_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ux_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    smoke_cur: ti.types.ndarray(dtype=ti.f32, ndim=2),
    smoke_alt: ti.types.ndarray(dtype=ti.f32, ndim=2),
    old_obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    new_obs: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
):
    """Smoothly reconcile cells whose solid/fluid state changed via brush or preset edit."""
    for i, j in rho_buf:
        was_solid = old_obs[i, j] != 0
        is_solid = new_obs[i, j] != 0
        if is_solid and not was_solid:
            rho_buf[i, j] = 1.0
            ux_buf[i, j] = 0.0
            uy_buf[i, j] = 0.0
            smoke_cur[i, j] = 0.0
            smoke_alt[i, j] = 0.0
            for q in ti.static(range(9)):
                eq0 = _feq_scalar(
                    _W[q], ti.cast(_CX[q], ti.f32), ti.cast(_CY[q], ti.f32), 1.0, 0.0, 0.0
                )
                f_cur[q, i, j] = eq0
                f_alt[q, i, j] = eq0
        elif was_solid and not is_solid:
            rho_sum = 0.0
            ux_sum = 0.0
            uy_sum = 0.0
            s_sum = 0.0
            cnt = 0.0
            for di in ti.static((-1, 0, 1)):
                for dj in ti.static((-1, 0, 1)):
                    ni = i + di
                    nj = j + dj
                    if 0 <= ni < nx and 0 <= nj < ny:
                        if old_obs[ni, nj] == 0 and new_obs[ni, nj] == 0:
                            rho_sum += rho_buf[ni, nj]
                            ux_sum += ux_buf[ni, nj]
                            uy_sum += uy_buf[ni, nj]
                            s_sum += smoke_cur[ni, nj]
                            cnt += 1.0
            r_init = 1.0
            ux_init = 0.0
            uy_init = 0.0
            s_init = 0.0
            if cnt > 0.5:
                r_init = ti.min(1.15, ti.max(0.85, rho_sum / cnt))
                ux_init = ti.min(0.18, ti.max(-0.18, ux_sum / cnt))
                uy_init = ti.min(0.18, ti.max(-0.18, uy_sum / cnt))
                s_init = s_sum / cnt
            rho_buf[i, j] = r_init
            ux_buf[i, j] = ux_init
            uy_buf[i, j] = uy_init
            smoke_cur[i, j] = s_init
            smoke_alt[i, j] = s_init
            for q in ti.static(range(9)):
                eq = _feq_scalar(
                    _W[q],
                    ti.cast(_CX[q], ti.f32),
                    ti.cast(_CY[q], ti.f32),
                    r_init,
                    ux_init,
                    uy_init,
                )
                f_cur[q, i, j] = eq
                f_alt[q, i, j] = eq


@ti.kernel
def _lbm_zero_force_kernel(force_buf: ti.types.ndarray(dtype=ti.f32, ndim=1)):
    force_buf[0] = 0.0
    force_buf[1] = 0.0


@ti.kernel
def _lbm_d2q9_step_kernel(
    f_src: ti.types.ndarray(dtype=ti.f32, ndim=3),
    f_dst: ti.types.ndarray(dtype=ti.f32, ndim=3),
    rho_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ux_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    nu_t_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obstacle_buf: ti.types.ndarray(dtype=ti.i32, ndim=2),
    force_buf: ti.types.ndarray(dtype=ti.f32, ndim=1),
    nx: ti.i32,
    ny: ti.i32,
    tau0: ti.f32,
    smagorinsky_cs: ti.f32,
    u_in: ti.f32,
):
    """Fused pull-streaming + bounce-back + MEM force + free-slip + Zou-He + BGK/LES collide."""
    cs2 = smagorinsky_cs * smagorinsky_cs
    use_les = smagorinsky_cs > 1e-6

    for i, j in rho_buf:
        if obstacle_buf[i, j] != 0:
            rho_buf[i, j] = 1.0
            ux_buf[i, j] = 0.0
            uy_buf[i, j] = 0.0
            nu_t_buf[i, j] = 0.0
            continue

        # 1. Pull-stream from neighbors with half-way bounce-back & Momentum Exchange force
        loc = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        local_fx = 0.0
        local_fy = 0.0
        hit_solid = 0
        for q in ti.static(range(9)):
            si = i - _CX[q]
            sj = j - _CY[q]

            if sj < 0 or sj >= ny:
                rq = _REFL_Y[q]
                if 0 <= si < nx:
                    if obstacle_buf[si, j] != 0:
                        f_bb = f_src[_OPP[q], i, j]
                        loc[q] = f_bb
                    else:
                        loc[q] = f_src[rq, si, j]
                else:
                    loc[q] = f_src[rq, i, j]
            elif si < 0 or si >= nx:
                loc[q] = f_src[q, i, j]
            else:
                if obstacle_buf[si, sj] != 0:
                    f_bb = f_src[_OPP[q], i, j]
                    loc[q] = f_bb
                    # Momentum transferred from fluid onto solid across half-way link:
                    # F = 2 * c_opp * f_bb = -2 * c_q * f_bb
                    local_fx += -2.0 * ti.cast(_CX[q], ti.f32) * f_bb
                    local_fy += -2.0 * ti.cast(_CY[q], ti.f32) * f_bb
                    hit_solid = 1
                else:
                    loc[q] = f_src[q, si, sj]

        if hit_solid != 0:
            ti.atomic_add(force_buf[0], local_fx)
            ti.atomic_add(force_buf[1], local_fy)

        # 2. Boundary conditions on left inlet (i == 0) and right outlet (i == nx - 1)
        if i == 0:
            if j == 0 or j == ny - 1:
                for q in ti.static(range(9)):
                    loc[q] = _feq_scalar(
                        _W[q], ti.cast(_CX[q], ti.f32), ti.cast(_CY[q], ti.f32), 1.0, u_in, 0.0
                    )
            else:
                rho_in = (loc[0] + loc[2] + loc[4] + 2.0 * (loc[3] + loc[6] + loc[7])) / (
                    1.0 - u_in
                )
                rho_in = ti.min(1.25, ti.max(0.75, rho_in))
                rux = rho_in * u_in
                loc[1] = loc[3] + (2.0 / 3.0) * rux
                loc[5] = loc[7] - 0.5 * (loc[2] - loc[4]) + (1.0 / 6.0) * rux
                loc[8] = loc[6] + 0.5 * (loc[2] - loc[4]) + (1.0 / 6.0) * rux
        elif i == nx - 1:
            # Compute race-free neighbor velocity directly from read-only f_src[nx - 2, j]
            nb_r = 0.0
            nb_mx = 0.0
            nb_my = 0.0
            for q in ti.static(range(9)):
                fq_nb = f_src[q, nx - 2, j]
                nb_r += fq_nb
                nb_mx += ti.cast(_CX[q], ti.f32) * fq_nb
                nb_my += ti.cast(_CY[q], ti.f32) * fq_nb
            nb_inv = 1.0 / ti.max(0.5, nb_r)
            if j == 0 or j == ny - 1:
                u_edge = ti.min(0.24, ti.max(-0.05, nb_mx * nb_inv))
                for q in ti.static(range(9)):
                    loc[q] = _feq_scalar(
                        _W[q], ti.cast(_CX[q], ti.f32), ti.cast(_CY[q], ti.f32), 1.0, u_edge, 0.0
                    )
            else:
                uy_out = ti.min(0.20, ti.max(-0.20, nb_my * nb_inv))
                ux_out = -1.0 + (loc[0] + loc[2] + loc[4] + 2.0 * (loc[1] + loc[5] + loc[8]))
                ux_out = ti.min(0.26, ti.max(-0.10, ux_out))
                loc[3] = loc[1] - (2.0 / 3.0) * ux_out
                loc[6] = loc[8] - 0.5 * (loc[2] - loc[4]) - (1.0 / 6.0) * ux_out + 0.5 * uy_out
                loc[7] = loc[5] + 0.5 * (loc[2] - loc[4]) - (1.0 / 6.0) * ux_out - 0.5 * uy_out

        # 3. Macroscopic density and velocity
        rho = (
            loc[0]
            + loc[1]
            + loc[2]
            + loc[3]
            + loc[4]
            + loc[5]
            + loc[6]
            + loc[7]
            + loc[8]
        )
        rho_safe = ti.min(1.5, ti.max(0.5, rho))
        inv_rho = 1.0 / rho_safe
        ux = ((loc[1] + loc[5] + loc[8]) - (loc[3] + loc[6] + loc[7])) * inv_rho
        uy = ((loc[2] + loc[5] + loc[6]) - (loc[4] + loc[7] + loc[8])) * inv_rho

        speed2 = ux * ux + uy * uy
        max_u = 0.28
        if speed2 > max_u * max_u:
            scale = max_u / ti.sqrt(speed2)
            ux *= scale
            uy *= scale

        rho_buf[i, j] = rho_safe
        ux_buf[i, j] = ux
        uy_buf[i, j] = uy

        # 4. Compute equilibrium & optional local Smagorinsky LES relaxation time
        feq_vec = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        pi_xx = 0.0
        pi_yy = 0.0
        pi_xy = 0.0
        for q in ti.static(range(9)):
            cx_f = ti.cast(_CX[q], ti.f32)
            cy_f = ti.cast(_CY[q], ti.f32)
            feq_q = _feq_scalar(_W[q], cx_f, cy_f, rho_safe, ux, uy)
            feq_vec[q] = feq_q
            if use_les:
                f_neq = loc[q] - feq_q
                pi_xx += cx_f * cx_f * f_neq
                pi_yy += cy_f * cy_f * f_neq
                pi_xy += cx_f * cy_f * f_neq

        tau_eff = tau0
        pi_diff = 0.5 * (pi_xx - pi_yy)
        if use_les:
            # Deviatoric (traceless) stress norm for Smagorinsky LES
            pi_mag = ti.sqrt(2.0 * pi_diff * pi_diff + 2.0 * pi_xy * pi_xy)
            tau_eff = 0.5 * (tau0 + ti.sqrt(tau0 * tau0 + _SQRT2_18 * cs2 * pi_mag * inv_rho))
            tau_eff = ti.max(0.503, tau_eff)
            nu_t_buf[i, j] = (tau_eff - tau0) / 3.0
        else:
            nu_t_buf[i, j] = 0.0

        eff_omega = 1.0 / tau_eff
        # Acoustic sponges at left inlet & right outlet damp high-Re boundary reflections
        if i <= 6:
            inlet_sponge = ti.cast(7 - i, ti.f32) / 7.0
            eff_omega = eff_omega * (1.0 - 0.55 * inlet_sponge) + 1.0 * (0.55 * inlet_sponge)
        elif i >= nx - 7:
            sponge = ti.cast(i - (nx - 8), ti.f32) / 7.0
            eff_omega = eff_omega * (1.0 - 0.55 * sponge) + 1.0 * (0.55 * sponge)

        for q in ti.static(range(9)):
            if use_les:
                # Traceless Regularized LBM (MRT with omega_bulk = omega_ghost = 1.0):
                # damps compressible acoustic & 2Δx checkerboard modes while preserving
                # exact shear viscosity ν = (tau_eff - 0.5) / 3 and Smagorinsky LES ν_t
                cx_f = ti.cast(_CX[q], ti.f32)
                cy_f = ti.cast(_CY[q], ti.f32)
                f1_shear = (
                    4.5
                    * _W[q]
                    * ((cx_f * cx_f - cy_f * cy_f) * pi_diff + 2.0 * cx_f * cy_f * pi_xy)
                )
                f_dst[q, i, j] = feq_vec[q] + (1.0 - eff_omega) * f1_shear
            else:
                f_dst[q, i, j] = loc[q] + eff_omega * (feq_vec[q] - loc[q])


@ti.kernel
def _advect_smoke_kernel(
    smoke_src: ti.types.ndarray(dtype=ti.f32, ndim=2),
    smoke_dst: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ux_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obstacle_buf: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    smoke_lines: ti.i32,
    dt_scale: ti.f32,
):
    """Semi-Lagrangian advection of wind-tunnel smoke rake dye."""
    for i, j in smoke_dst:
        if obstacle_buf[i, j] != 0:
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

        bx = ti.cast(i, ti.f32) - ux_buf[i, j] * dt_scale
        by = ti.cast(j, ti.f32) - uy_buf[i, j] * dt_scale
        bx = ti.min(ti.cast(nx - 2, ti.f32), ti.max(0.0, bx))
        by = ti.min(ti.cast(ny - 2, ti.f32), ti.max(0.0, by))

        i0 = ti.cast(ti.floor(bx), ti.i32)
        j0 = ti.cast(ti.floor(by), ti.i32)
        fx = bx - ti.cast(i0, ti.f32)
        fy = by - ti.cast(j0, ti.f32)

        v00 = smoke_src[i0, j0] if obstacle_buf[i0, j0] == 0 else 0.0
        v10 = smoke_src[i0 + 1, j0] if obstacle_buf[i0 + 1, j0] == 0 else 0.0
        v01 = smoke_src[i0, j0 + 1] if obstacle_buf[i0, j0 + 1] == 0 else 0.0
        v11 = smoke_src[i0 + 1, j0 + 1] if obstacle_buf[i0 + 1, j0 + 1] == 0 else 0.0

        val = (
            (1.0 - fx) * (1.0 - fy) * v00
            + fx * (1.0 - fy) * v10
            + (1.0 - fx) * fy * v01
            + fx * fy * v11
        )
        smoke_dst[i, j] = val * 0.9994


@ti.kernel
def _extract_field_kernel(
    rho_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ux_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    smoke_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obstacle_buf: ti.types.ndarray(dtype=ti.i32, ndim=2),
    out_f32: ti.types.ndarray(dtype=ti.f32, ndim=2),
    out_q: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    field_id: ti.i32,
    min_val: ti.f32,
    inv_span: ti.f32,
):
    """Compute requested scalar field in display orientation (row = ny-1-j, col = i) and quantize."""
    for row, col in out_f32:
        i = col
        j = ny - 1 - row
        val = 0.0

        if obstacle_buf[i, j] == 0:
            if field_id == 0:
                ux = ux_buf[i, j]
                uy = uy_buf[i, j]
                val = ti.sqrt(ux * ux + uy * uy)
            elif field_id == 1:
                if 0 < i < nx - 1 and 0 < j < ny - 1:
                    if (
                        obstacle_buf[i + 1, j] == 0
                        and obstacle_buf[i - 1, j] == 0
                        and obstacle_buf[i, j + 1] == 0
                        and obstacle_buf[i, j - 1] == 0
                    ):
                        dv_dx = 0.5 * (uy_buf[i + 1, j] - uy_buf[i - 1, j])
                        du_dy = 0.5 * (ux_buf[i, j + 1] - ux_buf[i, j - 1])
                        val = dv_dx - du_dy
            elif field_id == 2:
                val = (rho_buf[i, j] - 1.0) / 3.0
            else:
                val = smoke_buf[i, j]

        out_f32[row, col] = val
        norm = (val - min_val) * inv_span
        clamped = ti.min(1.0, ti.max(0.0, norm))
        out_q[row, col] = ti.cast(clamped * 255.0 + 0.5, ti.i32)


@ti.kernel
def _compute_lbm_stats_kernel(
    ux_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ux_prev: ti.types.ndarray(dtype=ti.f32, ndim=2),
    uy_prev: ti.types.ndarray(dtype=ti.f32, ndim=2),
    nu_t_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obstacle_buf: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    col_stats: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    """Atomic-free per-column reduction (avoids Metal f32 CAS spin-loop contention)."""
    for i in range(nx):
        max_u = 0.0
        max_nut = 0.0
        sum_d2 = 0.0
        sum_u2 = 0.0
        for j in range(ny):
            if obstacle_buf[i, j] == 0:
                ux = ux_buf[i, j]
                uy = uy_buf[i, j]
                u2 = ux * ux + uy * uy
                s = ti.sqrt(u2)
                dux = ux - ux_prev[i, j]
                duy = uy - uy_prev[i, j]
                if s > max_u:
                    max_u = s
                nut = nu_t_buf[i, j]
                if nut > max_nut:
                    max_nut = nut
                sum_d2 += dux * dux + duy * duy
                sum_u2 += u2
        col_stats[i, 0] = max_u
        col_stats[i, 1] = max_nut
        col_stats[i, 2] = sum_d2
        col_stats[i, 3] = sum_u2


class Lbm2DSolver(BaseSolver):
    """2D Lattice Boltzmann (D2Q9 BGK) wind-tunnel solver on Taichi GPU."""

    name = "lbm_2d"
    label = "2D LBM (D2Q9 BGK)"
    description = (
        "Классический метод решёточных уравнений Больцмана D2Q9 (BGK) на GPU: "
        "вход Zou–He, открытый выход, bounce-back и перенос дыма. Оптимален для Re 50–400."
    )
    dimension = 2
    supports_brush = True
    supports_presets = True
    default_substeps = 8

    supported_fields = (
        FieldSpec(
            name="vorticity",
            field_id=FIELD_IDS["vorticity"],
            label="Завихрённость",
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
            name="smoke",
            field_id=FIELD_IDS["smoke"],
            label="Дым (струи)",
            units="конц.",
            default_colormap="smoke",
            diverging=False,
        ),
    )

    def __init__(
        self,
        width: int = 384,
        height: int = 192,
        *,
        use_les: bool = False,
        smagorinsky_cs: float = 0.16,
    ) -> None:
        init_taichi()
        super().__init__(width=width, height=height)

        self._use_les: bool = bool(use_les)
        self._smagorinsky_cs: float = float(smagorinsky_cs) if use_les else 0.0

        # LES allows much lower molecular viscosity (higher Re) cleanly
        self._u_inlet: float = 0.095 if use_les else 0.085
        self._viscosity: float = 0.003 if use_les else 0.020
        self._min_viscosity: float = 0.0005 if use_les else 0.005
        self._smoke_lines: int = 9

        self._preset_cfg = PresetConfig(
            preset="cylinder",
            naca_code="2412",
            aoa_deg=0.0,
            size_ratio=0.22,
            center_x_ratio=0.26,
            center_y_ratio=0.50,
        )
        self._char_length: float = 0.22 * height
        self._solid_cells: int = 0

        self._f_idx: int = 0
        self._smoke_idx: int = 0

        self._f_bufs: list[Any] = []
        self._smoke_bufs: list[Any] = []
        self._rho_nd: Any = None
        self._ux_nd: Any = None
        self._uy_nd: Any = None
        self._ux_prev_nd: Any = None
        self._uy_prev_nd: Any = None
        self._nu_t_nd: Any = None
        self._obs_nd: Any = None
        self._obs_prev_nd: Any = None
        self._out_f32_nd: Any = None
        self._out_q_nd: Any = None
        self._stats_nd: Any = None
        self._force_nd: Any = None

        self._last_fx_lat: float = 0.0
        self._last_fy_lat: float = 0.0
        self._last_substeps: int = 1
        self._last_residual: float = 1.0

        self._obstacle_np: np.ndarray = np.zeros((height, width), dtype=np.uint8)
        self._allocate_buffers(width, height)
        self.apply_preset(self._preset_cfg, reset_flow=True)

    def _allocate_buffers(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        nx, ny = self.width, self.height

        self._f_bufs = [
            ti.ndarray(dtype=ti.f32, shape=(9, nx, ny)),
            ti.ndarray(dtype=ti.f32, shape=(9, nx, ny)),
        ]
        self._smoke_bufs = [
            ti.ndarray(dtype=ti.f32, shape=(nx, ny)),
            ti.ndarray(dtype=ti.f32, shape=(nx, ny)),
        ]
        self._rho_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny))
        self._ux_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny))
        self._uy_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny))
        self._ux_prev_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny))
        self._uy_prev_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny))
        self._nu_t_nd = ti.ndarray(dtype=ti.f32, shape=(nx, ny))
        self._obs_nd = ti.ndarray(dtype=ti.i32, shape=(nx, ny))
        self._obs_prev_nd = ti.ndarray(dtype=ti.i32, shape=(nx, ny))

        self._out_f32_nd = ti.ndarray(dtype=ti.f32, shape=(ny, nx))
        self._out_q_nd = ti.ndarray(dtype=ti.i32, shape=(ny, nx))
        self._stats_nd = ti.ndarray(dtype=ti.f32, shape=(nx, 4))
        self._force_nd = ti.ndarray(dtype=ti.f32, shape=(2,))

        self._f_idx = 0
        self._smoke_idx = 0

    def _upload_obstacle_mask(self, mask: np.ndarray, *, reconcile: bool) -> None:
        clean = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.uint8)
        clean[:, :4] = 0
        clean[:, -4:] = 0
        clean[:2, :] = 0
        clean[-2:, :] = 0

        prev_phys = np.ascontiguousarray(np.flipud(self._obstacle_np).T, dtype=np.int32)
        new_phys = np.ascontiguousarray(np.flipud(clean).T, dtype=np.int32)

        self._obstacle_np = clean
        self._solid_cells = int(clean.sum())

        if reconcile:
            self._obs_prev_nd.from_numpy(prev_phys)
            self._obs_nd.from_numpy(new_phys)
            _reconcile_obstacle_kernel(
                self._f_bufs[self._f_idx],
                self._f_bufs[1 - self._f_idx],
                self._rho_nd,
                self._ux_nd,
                self._uy_nd,
                self._smoke_bufs[self._smoke_idx],
                self._smoke_bufs[1 - self._smoke_idx],
                self._obs_prev_nd,
                self._obs_nd,
                self.width,
                self.height,
            )
            ti.sync()
        else:
            self._obs_nd.from_numpy(new_phys)

    def _init_flow_fields(self) -> None:
        self.step_count = 0
        self._f_idx = 0
        self._smoke_idx = 0
        _init_lbm_kernel(
            self._f_bufs[0],
            self._f_bufs[1],
            self._rho_nd,
            self._ux_nd,
            self._uy_nd,
            self._smoke_bufs[0],
            self._smoke_bufs[1],
            self._nu_t_nd,
            self._obs_nd,
            self.width,
            self.height,
            self._u_inlet,
        )
        self._ux_prev_nd.copy_from(self._ux_nd)
        self._uy_prev_nd.copy_from(self._uy_nd)
        self._last_fx_lat = 0.0
        self._last_fy_lat = 0.0
        self._last_residual = 1.0
        ti.sync()

    def apply_preset(self, config: PresetConfig, *, reset_flow: bool = False) -> None:
        self._preset_cfg = config
        mask, char_len = build_preset_mask(self.width, self.height, config)
        self._char_length = char_len
        if reset_flow:
            self._upload_obstacle_mask(mask, reconcile=False)
            self._init_flow_fields()
        else:
            self._upload_obstacle_mask(mask, reconcile=True)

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
        self._upload_obstacle_mask(updated, reconcile=True)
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
        empty = np.zeros((self.height, self.width), dtype=np.uint8)
        self._upload_obstacle_mask(empty, reconcile=True)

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
        self._upload_obstacle_mask(arr, reconcile=True)

    def get_obstacle_mask(self) -> np.ndarray:
        return self._obstacle_np

    @property
    def tau(self) -> float:
        return 3.0 * self._viscosity + 0.5

    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        if "u_inlet" in params:
            self._u_inlet = float(np.clip(float(params["u_inlet"]), 0.015, 0.14))
        if "viscosity" in params:
            self._viscosity = float(
                np.clip(float(params["viscosity"]), self._min_viscosity, 0.08)
            )
        if "smoke_lines" in params:
            self._smoke_lines = int(np.clip(int(params["smoke_lines"]), 1, 19))
        if self._use_les and "smagorinsky_cs" in params:
            self._smagorinsky_cs = float(np.clip(float(params["smagorinsky_cs"]), 0.04, 0.35))
        return self.get_params()

    def get_params(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "u_inlet": round(self._u_inlet, 4),
            "viscosity": round(self._viscosity, 4),
            "smoke_lines": self._smoke_lines,
            "preset": self._preset_cfg.preset,
            "naca_code": self._preset_cfg.naca_code,
            "aoa_deg": round(self._preset_cfg.aoa_deg, 1),
            "size_ratio": round(self._preset_cfg.size_ratio, 3),
            "center_x_ratio": round(self._preset_cfg.center_x_ratio, 3),
            "center_y_ratio": round(self._preset_cfg.center_y_ratio, 3),
        }
        if self._use_les:
            out["smagorinsky_cs"] = round(self._smagorinsky_cs, 3)
        return out

    def step(self, substeps: int = 8) -> float:
        substeps = max(1, min(40, int(substeps)))
        tau0 = self.tau
        cs = self._smagorinsky_cs if self._use_les else 0.0

        t0 = time.perf_counter()
        self._ux_prev_nd.copy_from(self._ux_nd)
        self._uy_prev_nd.copy_from(self._uy_nd)
        _lbm_zero_force_kernel(self._force_nd)

        for _ in range(substeps):
            src = self._f_bufs[self._f_idx]
            dst = self._f_bufs[1 - self._f_idx]
            _lbm_d2q9_step_kernel(
                src,
                dst,
                self._rho_nd,
                self._ux_nd,
                self._uy_nd,
                self._nu_t_nd,
                self._obs_nd,
                self._force_nd,
                self.width,
                self.height,
                tau0,
                cs,
                self._u_inlet,
            )
            self._f_idx = 1 - self._f_idx
            self.step_count += 1

        smoke_iters = max(1, (substeps + 1) // 2)
        dt_smoke = float(substeps) / float(smoke_iters)
        for _ in range(smoke_iters):
            s_src = self._smoke_bufs[self._smoke_idx]
            s_dst = self._smoke_bufs[1 - self._smoke_idx]
            _advect_smoke_kernel(
                s_src,
                s_dst,
                self._ux_nd,
                self._uy_nd,
                self._obs_nd,
                self.width,
                self.height,
                self._smoke_lines,
                dt_smoke,
            )
            self._smoke_idx = 1 - self._smoke_idx

        ti.sync()
        force_np = self._force_nd.to_numpy()
        self._last_fx_lat = float(force_np[0]) / float(substeps)
        self._last_fy_lat = float(force_np[1]) / float(substeps)
        self._last_substeps = substeps
        return (time.perf_counter() - t0) * 1000.0

    def _field_spec_and_bounds(self, field_name: str) -> tuple[FieldSpec, float, float]:
        u = max(0.02, self._u_inlet)
        if field_name == "vorticity":
            spec = self.supported_fields[0]
            vmax = max(0.008, (0.34 if self._use_les else 0.26) * u)
            return spec, -vmax, vmax
        if field_name == "pressure":
            spec = self.supported_fields[2]
            pmax = max(0.002, 1.35 * u * u)
            return spec, -pmax, pmax
        if field_name == "smoke":
            spec = self.supported_fields[3]
            return spec, 0.0, 1.0

        spec = self.supported_fields[1]
        return spec, 0.0, max(0.04, 1.75 * u)

    def get_field(self, field_name: str, *, as_float32: bool = False) -> FieldData:
        spec, min_val, max_val = self._field_spec_and_bounds(field_name)
        inv_span = 1.0 / max(max_val - min_val, 1e-7)
        _extract_field_kernel(
            self._rho_nd,
            self._ux_nd,
            self._uy_nd,
            self._smoke_bufs[self._smoke_idx],
            self._obs_nd,
            self._out_f32_nd,
            self._out_q_nd,
            self.width,
            self.height,
            spec.field_id,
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
        _compute_lbm_stats_kernel(
            self._ux_nd,
            self._uy_nd,
            self._ux_prev_nd,
            self._uy_prev_nd,
            self._nu_t_nd,
            self._obs_nd,
            self.width,
            self.height,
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

        # Dimensionless aerodynamic force coefficients via Momentum Exchange
        q_ref = 0.5 * (self._u_inlet**2) * max(self._char_length, 1.0)
        if self._solid_cells > 0 and q_ref > 1e-10:
            cd = self._last_fx_lat / q_ref
            cl = self._last_fy_lat / q_ref
            l_over_d = cl / cd if abs(cd) > 1e-3 else 0.0
        else:
            cd, cl, l_over_d = 0.0, 0.0, 0.0

        reynolds = (self._u_inlet * self._char_length) / max(self._viscosity, 1e-6)
        mach_lattice = self._u_inlet * math.sqrt(3.0)
        metrics: dict[str, Any] = {
            "reynolds": round(reynolds, 1),
            "tau": round(self.tau, 4),
            "mach_lattice": round(mach_lattice, 3),
            "max_speed": round(max_u, 4),
            "fx_lat": round(self._last_fx_lat, 6),
            "fy_lat": round(self._last_fy_lat, 6),
            "cd": round(cd, 4),
            "cl": round(cl, 4),
            "l_over_d": round(l_over_d, 3),
            "residual": float(f"{residual:.3e}"),
            "solid_cells": self._solid_cells,
            "char_length": round(self._char_length, 1),
            "cells": self.width * self.height,
        }
        if self._use_les:
            metrics["max_nu_t"] = round(max_nu_t, 5)
        return metrics

    def probe(self, x: int, y: int) -> dict[str, Any]:
        col = int(np.clip(x, 0, self.width - 1))
        row = int(np.clip(y, 0, self.height - 1))
        j = self.height - 1 - row
        is_solid = bool(self._obstacle_np[row, col])

        ux = float(self._ux_nd[col, j])
        uy = float(self._uy_nd[col, j])
        rho = float(self._rho_nd[col, j])
        smoke = float(self._smoke_bufs[self._smoke_idx][col, j])
        speed = math.sqrt(ux * ux + uy * uy)
        pressure = (rho - 1.0) / 3.0

        vort = 0.0
        if not is_solid and 0 < col < self.width - 1 and 0 < j < self.height - 1:
            vort = 0.5 * (
                float(self._uy_nd[col + 1, j]) - float(self._uy_nd[col - 1, j])
            ) - 0.5 * (
                float(self._ux_nd[col, j + 1]) - float(self._ux_nd[col, j - 1])
            )

        res: dict[str, Any] = {
            "x": col,
            "y": row,
            "phys_y": j,
            "is_solid": is_solid,
            "ux": round(ux, 4),
            "uy": round(uy, 4),
            "speed": round(speed, 4),
            "vorticity": round(vort, 5),
            "pressure": round(pressure, 5),
            "smoke": round(smoke, 3),
        }
        if self._use_les:
            res["nu_t"] = round(float(self._nu_t_nd[col, j]), 5)
        return res


class LbmLes2DSolver(Lbm2DSolver):
    """2D LBM D2Q9 solver with local Smagorinsky Large Eddy Simulation (LES)."""

    name = "lbm_les_2d"
    label = "2D LBM + Smagorinsky LES"
    description = (
        "D2Q9 LBM с подсеточной моделью турбулентности Смагоринского (LES): "
        "локальная турбулентная вязкость ν_t по тензору неравновесных напряжений. "
        "Устойчив при высоких Re (до 5 000+)."
    )

    def __init__(self, width: int = 384, height: int = 192) -> None:
        super().__init__(width=width, height=height, use_les=True, smagorinsky_cs=0.16)
