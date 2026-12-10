"""Shared Taichi GPU kernels for 3D slicing, Q-criterion, tracer particles, and streamlines.

Note: Intentionally omits ``from __future__ import annotations`` because Taichi inspects
live type annotations on ``@ti.kernel`` / ``@ti.func`` parameters.
"""

import taichi as ti

SLICE_AXIS_TO_ID = {"xy": 0, "xz": 1, "yz": 2}


@ti.func
def _sample_vel_3d(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    px: ti.f32,
    py: ti.f32,
    pz: ti.f32,
) -> ti.types.vector(3, ti.f32):
    """Trilinear interpolation of the 3D velocity vector at continuous cell coords."""
    cx = ti.min(ti.cast(nx - 2, ti.f32), ti.max(0.0, px))
    cy = ti.min(ti.cast(ny - 2, ti.f32), ti.max(0.0, py))
    cz = ti.min(ti.cast(nz - 2, ti.f32), ti.max(0.0, pz))

    i0 = ti.cast(ti.floor(cx), ti.i32)
    j0 = ti.cast(ti.floor(cy), ti.i32)
    k0 = ti.cast(ti.floor(cz), ti.i32)
    fx = cx - ti.cast(i0, ti.f32)
    fy = cy - ti.cast(j0, ti.f32)
    fz = cz - ti.cast(k0, ti.f32)

    i1 = i0 + 1
    j1 = j0 + 1
    k1 = k0 + 1

    w000 = (1.0 - fx) * (1.0 - fy) * (1.0 - fz)
    w100 = fx * (1.0 - fy) * (1.0 - fz)
    w010 = (1.0 - fx) * fy * (1.0 - fz)
    w110 = fx * fy * (1.0 - fz)
    w001 = (1.0 - fx) * (1.0 - fy) * fz
    w101 = fx * (1.0 - fy) * fz
    w011 = (1.0 - fx) * fy * fz
    w111 = fx * fy * fz

    vx = (
        w000 * ux[i0, j0, k0]
        + w100 * ux[i1, j0, k0]
        + w010 * ux[i0, j1, k0]
        + w110 * ux[i1, j1, k0]
        + w001 * ux[i0, j0, k1]
        + w101 * ux[i1, j0, k1]
        + w011 * ux[i0, j1, k1]
        + w111 * ux[i1, j1, k1]
    )
    vy = (
        w000 * uy[i0, j0, k0]
        + w100 * uy[i1, j0, k0]
        + w010 * uy[i0, j1, k0]
        + w110 * uy[i1, j1, k0]
        + w001 * uy[i0, j0, k1]
        + w101 * uy[i1, j0, k1]
        + w011 * uy[i0, j1, k1]
        + w111 * uy[i1, j1, k1]
    )
    vz = (
        w000 * uz[i0, j0, k0]
        + w100 * uz[i1, j0, k0]
        + w010 * uz[i0, j1, k0]
        + w110 * uz[i1, j1, k0]
        + w001 * uz[i0, j0, k1]
        + w101 * uz[i1, j0, k1]
        + w011 * uz[i0, j1, k1]
        + w111 * uz[i1, j1, k1]
    )
    return ti.Vector([vx, vy, vz])


@ti.func
def _compute_cell_scalar_3d(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    p_or_rho: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    i: ti.i32,
    j: ti.i32,
    k: ti.i32,
    field_id: ti.i32,
    axis_id: ti.i32,
    is_lbm_rho: ti.i32,
) -> ti.f32:
    """Evaluate requested 3D scalar field at voxel (i, j, k).

    field_id:
      0 -> speed |V|
      1 -> signed out-of-plane vorticity (ω_z on XY, ω_y on XZ, ω_x on YZ)
      2 -> pressure Δp
      5 -> Q-criterion 0.5 * (||Ω||^2 - ||S||^2)
    """
    val = 0.0
    if obs[i, j, k] == 0:
        if field_id == 0:
            vx = ux[i, j, k]
            vy = uy[i, j, k]
            vz = uz[i, j, k]
            val = ti.sqrt(vx * vx + vy * vy + vz * vz)
        elif field_id == 2:
            raw = p_or_rho[i, j, k]
            val = (raw - 1.0) / 3.0 if is_lbm_rho != 0 else raw
        elif field_id == 1:
            if 0 < i < nx - 1 and 0 < j < ny - 1 and 0 < k < nz - 1:
                if axis_id == 0:
                    # XY slice -> ω_z = ∂uy/∂x - ∂ux/∂y
                    if (
                        obs[i + 1, j, k] == 0
                        and obs[i - 1, j, k] == 0
                        and obs[i, j + 1, k] == 0
                        and obs[i, j - 1, k] == 0
                    ):
                        val = 0.5 * (uy[i + 1, j, k] - uy[i - 1, j, k]) - 0.5 * (
                            ux[i, j + 1, k] - ux[i, j - 1, k]
                        )
                elif axis_id == 1:
                    # XZ slice -> ω_y = ∂ux/∂z - ∂uz/∂x
                    if (
                        obs[i + 1, j, k] == 0
                        and obs[i - 1, j, k] == 0
                        and obs[i, j, k + 1] == 0
                        and obs[i, j, k - 1] == 0
                    ):
                        val = 0.5 * (ux[i, j, k + 1] - ux[i, j, k - 1]) - 0.5 * (
                            uz[i + 1, j, k] - uz[i - 1, j, k]
                        )
                else:
                    # YZ slice -> streamwise ω_x = ∂uz/∂y - ∂uy/∂z (shows wingtip vortices!)
                    if (
                        obs[i, j + 1, k] == 0
                        and obs[i, j - 1, k] == 0
                        and obs[i, j, k + 1] == 0
                        and obs[i, j, k - 1] == 0
                    ):
                        val = 0.5 * (uz[i, j + 1, k] - uz[i, j - 1, k]) - 0.5 * (
                            uy[i, j, k + 1] - uy[i, j, k - 1]
                        )
        elif field_id == 5:
            # Q-criterion = 0.5 * (||Ω||^2 - ||S||^2)
            if 0 < i < nx - 1 and 0 < j < ny - 1 and 0 < k < nz - 1:
                if (
                    obs[i + 1, j, k] == 0
                    and obs[i - 1, j, k] == 0
                    and obs[i, j + 1, k] == 0
                    and obs[i, j - 1, k] == 0
                    and obs[i, j, k + 1] == 0
                    and obs[i, j, k - 1] == 0
                ):
                    dux_dx = 0.5 * (ux[i + 1, j, k] - ux[i - 1, j, k])
                    dux_dy = 0.5 * (ux[i, j + 1, k] - ux[i, j - 1, k])
                    dux_dz = 0.5 * (ux[i, j, k + 1] - ux[i, j, k - 1])

                    duy_dx = 0.5 * (uy[i + 1, j, k] - uy[i - 1, j, k])
                    duy_dy = 0.5 * (uy[i, j + 1, k] - uy[i, j - 1, k])
                    duy_dz = 0.5 * (uy[i, j, k + 1] - uy[i, j, k - 1])

                    duz_dx = 0.5 * (uz[i + 1, j, k] - uz[i - 1, j, k])
                    duz_dy = 0.5 * (uz[i, j + 1, k] - uz[i, j - 1, k])
                    duz_dz = 0.5 * (uz[i, j, k + 1] - uz[i, j, k - 1])

                    s_xy = 0.5 * (dux_dy + duy_dx)
                    s_xz = 0.5 * (dux_dz + duz_dx)
                    s_yz = 0.5 * (duy_dz + duz_dy)

                    o_xy = 0.5 * (dux_dy - duy_dx)
                    o_xz = 0.5 * (dux_dz - duz_dx)
                    o_yz = 0.5 * (duy_dz - duz_dy)

                    s2 = (
                        dux_dx * dux_dx
                        + duy_dy * duy_dy
                        + duz_dz * duz_dz
                        + 2.0 * (s_xy * s_xy + s_xz * s_xz + s_yz * s_yz)
                    )
                    o2 = 2.0 * (o_xy * o_xy + o_xz * o_xz + o_yz * o_yz)
                    val = ti.max(0.0, 0.5 * (o2 - s2))
    return val


@ti.kernel
def extract_slice_3d_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    p_or_rho: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    out_f32: ti.types.ndarray(dtype=ti.f32, ndim=2),
    out_q: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    axis_id: ti.i32,
    slice_idx: ti.i32,
    field_id: ti.i32,
    is_lbm_rho: ti.i32,
    min_val: ti.f32,
    inv_span: ti.f32,
):
    """Extract a 2D display-oriented slice (row 0 = top) directly on GPU."""
    for row, col in out_f32:
        i = 0
        j = 0
        k = 0
        if axis_id == 0:
            # XY (side view): shape (ny, nx)
            i = col
            j = ny - 1 - row
            k = slice_idx
        elif axis_id == 1:
            # XZ (top view): shape (nz, nx)
            i = col
            j = slice_idx
            k = nz - 1 - row
        else:
            # YZ (rear/front view): shape (ny, nz)
            i = slice_idx
            j = ny - 1 - row
            k = col

        val = _compute_cell_scalar_3d(
            ux,
            uy,
            uz,
            p_or_rho,
            obs,
            nx,
            ny,
            nz,
            i,
            j,
            k,
            field_id,
            axis_id,
            is_lbm_rho,
        )
        out_f32[row, col] = val
        norm = (val - min_val) * inv_span
        q_i = ti.cast(ti.round(ti.min(1.0, ti.max(0.0, norm)) * 255.0), ti.i32)
        out_q[row, col] = q_i


@ti.kernel
def extract_volume_3d_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    p_or_rho: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    out_vol: ti.types.ndarray(dtype=ti.f32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    field_id: ti.i32,
    is_lbm_rho: ti.i32,
):
    """Extract full 3D float32 scalar volume on demand (for VTK / isosurfaces)."""
    for i, j, k in out_vol:
        out_vol[i, j, k] = _compute_cell_scalar_3d(
            ux,
            uy,
            uz,
            p_or_rho,
            obs,
            nx,
            ny,
            nz,
            i,
            j,
            k,
            field_id,
            0,
            is_lbm_rho,
        )


@ti.kernel
def init_particles_3d_kernel(
    particles: ti.types.ndarray(dtype=ti.f32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    n_particles: ti.i32,
):
    """Seed 3D tracer particles on a staggered wind-tunnel grid for immediate visibility."""
    for idx in range(n_particles):
        # Deterministic Halton-like / golden-ratio quasi-random stratification
        f_idx = ti.cast(idx, ti.f32)
        fx = (f_idx * 0.61803398875) - ti.floor(f_idx * 0.61803398875)
        fy = (f_idx * 0.32471795724 + 0.13) - ti.floor(f_idx * 0.32471795724 + 0.13)
        fz = (f_idx * 0.22074408461 + 0.27) - ti.floor(f_idx * 0.22074408461 + 0.27)

        px = 2.0 + fx * ti.cast(nx - 6, ti.f32)
        py = 0.14 * ti.cast(ny, ti.f32) + fy * (0.72 * ti.cast(ny, ti.f32))
        pz = 0.14 * ti.cast(nz, ti.f32) + fz * (0.72 * ti.cast(nz, ti.f32))

        particles[idx, 0] = px
        particles[idx, 1] = py
        particles[idx, 2] = pz
        particles[idx, 3] = 0.0  # local velocity magnitude


@ti.kernel
def advect_particles_3d_kernel(
    particles: ti.types.ndarray(dtype=ti.f32, ndim=2),
    ux: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    n_particles: ti.i32,
    dt_scale: ti.f32,
    step_seed: ti.i32,
):
    """Advect 3D tracer particles with RK2 midpoint integration on GPU."""
    for idx in range(n_particles):
        px = particles[idx, 0]
        py = particles[idx, 1]
        pz = particles[idx, 2]

        v1 = _sample_vel_3d(ux, uy, uz, nx, ny, nz, px, py, pz)
        mx = px + 0.5 * dt_scale * v1[0]
        my = py + 0.5 * dt_scale * v1[1]
        mz = pz + 0.5 * dt_scale * v1[2]

        v2 = _sample_vel_3d(ux, uy, uz, nx, ny, nz, mx, my, mz)
        nx_p = px + dt_scale * v2[0]
        ny_p = py + dt_scale * v2[1]
        nz_p = pz + dt_scale * v2[2]

        spd = ti.sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2])

        respawn = 0
        if (
            nx_p < 1.0
            or nx_p >= ti.cast(nx - 2, ti.f32)
            or ny_p < 1.5
            or ny_p >= ti.cast(ny - 2, ti.f32)
            or nz_p < 1.5
            or nz_p >= ti.cast(nz - 2, ti.f32)
        ):
            respawn = 1
        else:
            ci = ti.cast(ti.round(nx_p), ti.i32)
            cj = ti.cast(ti.round(ny_p), ti.i32)
            ck = ti.cast(ti.round(nz_p), ti.i32)
            if 0 <= ci < nx and 0 <= cj < ny and 0 <= ck < nz:
                if obs[ci, cj, ck] != 0 or spd < 1e-5:
                    respawn = 1

        if respawn != 0:
            # Recycle cleanly on the upstream inlet rake
            h = ti.cast((idx * 1103515245 + step_seed * 12345) & 0x7FFFFFFF, ti.f32)
            fy = (h * 0.00001371) - ti.floor(h * 0.00001371)
            fz = (h * 0.00003197 + 0.37) - ti.floor(h * 0.00003197 + 0.37)
            nx_p = 2.0 + 2.0 * ((h * 0.0000731) - ti.floor(h * 0.0000731))
            ny_p = 0.16 * ti.cast(ny, ti.f32) + fy * (0.68 * ti.cast(ny, ti.f32))
            nz_p = 0.16 * ti.cast(nz, ti.f32) + fz * (0.68 * ti.cast(nz, ti.f32))
            vr = _sample_vel_3d(ux, uy, uz, nx, ny, nz, nx_p, ny_p, nz_p)
            spd = ti.sqrt(vr[0] * vr[0] + vr[1] * vr[1] + vr[2] * vr[2])

        particles[idx, 0] = nx_p
        particles[idx, 1] = ny_p
        particles[idx, 2] = nz_p
        particles[idx, 3] = spd


@ti.kernel
def compute_streamlines_3d_kernel(
    ux: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uy: ti.types.ndarray(dtype=ti.f32, ndim=3),
    uz: ti.types.ndarray(dtype=ti.f32, ndim=3),
    obs: ti.types.ndarray(dtype=ti.i32, ndim=3),
    out_lines: ti.types.ndarray(dtype=ti.f32, ndim=3),
    out_lengths: ti.types.ndarray(dtype=ti.i32, ndim=1),
    nx: ti.i32,
    ny: ti.i32,
    nz: ti.i32,
    n_rows: ti.i32,
    n_cols: ti.i32,
    max_steps: ti.i32,
    step_len: ti.f32,
):
    """Integrate 3D streamlines from an upstream YZ rake using RK2 on GPU.

    ``out_lines`` shape: ``(n_rows * n_cols, max_steps, 4)`` storing ``(x, y, z, speed)``.
    """
    n_lines = n_rows * n_cols
    for lid in range(n_lines):
        r = lid // n_cols
        c = lid % n_cols
        fy = (ti.cast(r, ti.f32) + 0.5) / ti.cast(ti.max(1, n_rows), ti.f32)
        fz = (ti.cast(c, ti.f32) + 0.5) / ti.cast(ti.max(1, n_cols), ti.f32)

        px = 3.0
        py = 0.16 * ti.cast(ny, ti.f32) + fy * (0.68 * ti.cast(ny, ti.f32))
        pz = 0.16 * ti.cast(nz, ti.f32) + fz * (0.68 * ti.cast(nz, ti.f32))

        valid_len = 0
        stopped = 0
        for s in range(max_steps):
            if stopped == 0:
                v1 = _sample_vel_3d(ux, uy, uz, nx, ny, nz, px, py, pz)
                spd1 = ti.sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2])
                out_lines[lid, s, 0] = px
                out_lines[lid, s, 1] = py
                out_lines[lid, s, 2] = pz
                out_lines[lid, s, 3] = spd1
                valid_len = s + 1

                if spd1 < 1e-6:
                    stopped = 1
                else:
                    inv_s1 = step_len / spd1
                    mx = px + 0.5 * inv_s1 * v1[0]
                    my = py + 0.5 * inv_s1 * v1[1]
                    mz = pz + 0.5 * inv_s1 * v1[2]
                    v2 = _sample_vel_3d(ux, uy, uz, nx, ny, nz, mx, my, mz)
                    spd2 = ti.sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2])
                    if spd2 < 1e-6:
                        stopped = 1
                    else:
                        inv_s2 = step_len / spd2
                        px = px + inv_s2 * v2[0]
                        py = py + inv_s2 * v2[1]
                        pz = pz + inv_s2 * v2[2]

                        ci = ti.cast(ti.round(px), ti.i32)
                        cj = ti.cast(ti.round(py), ti.i32)
                        ck = ti.cast(ti.round(pz), ti.i32)
                        if (
                            px < 0.5
                            or px >= ti.cast(nx - 1.5, ti.f32)
                            or py < 0.5
                            or py >= ti.cast(ny - 1.5, ti.f32)
                            or pz < 0.5
                            or pz >= ti.cast(nz - 1.5, ti.f32)
                            or (
                                0 <= ci < nx
                                and 0 <= cj < ny
                                and 0 <= ck < nz
                                and obs[ci, cj, ck] != 0
                            )
                        ):
                            stopped = 1
        out_lengths[lid] = valid_len
