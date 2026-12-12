"""SI <-> Lattice unit conversion and numerical stability diagnostics for AeroLab.

Converts physical engineering inputs (U [m/s], rho [kg/m^3], nu [m^2/s], L [m])
into dimensionless similarity parameters (Re, Ma_lattice) and LBM/grid scaling
factors (dx, dt, C_u, C_p, C_omega, force_scale) with honest stability checks.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class EngineeringConfig:
    """Physical fluid and reference-length specification in SI units."""

    u_si: float = 10.0  # freestream speed [m/s]
    rho_si: float = 1.225  # density [kg/m^3] (ISA sea-level air)
    nu_si: float = 1.516e-5  # kinematic viscosity [m^2/s] (air @ 20 C)
    length_si: float = 0.10  # characteristic chord or diameter [m]
    fluid_preset: str = "air"  # 'air' | 'water' | 'benchmark_re100' | 'custom'


@dataclass(frozen=True)
class UnitMapping:
    """Computed lattice mapping, SI scale factors, and stability status."""

    re_target: float
    re_effective: float
    u_lat: float
    nu_lat: float
    tau: float
    mach_lattice: float
    dx_m: float
    dt_s: float
    vel_scale: float  # (m/s) per (lu/ts)
    pressure_scale: float  # Pa per lattice pressure unit
    vorticity_scale: float  # (1/s) per (1/ts)
    force_scale: float  # (N/m) in 2D or (N) in 3D per lattice force unit
    q_dyn_si: float  # 0.5 * rho_si * u_si^2 [Pa]
    stability_status: str  # 'ok' | 'warning'
    stability_message: str
    is_clamped: bool
    ref_area_m2: float = 0.0  # physical reference area [m^2] in 3D (0 in 2D)
    force_units: str = "Н/м"  # "Н/м" (2D per unit span) | "Н" (3D)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


FLUID_PRESETS_SI: dict[str, EngineeringConfig] = {
    "air": EngineeringConfig(
        u_si=10.0,
        rho_si=1.225,
        nu_si=1.516e-5,
        length_si=0.10,
        fluid_preset="air",
    ),
    "water": EngineeringConfig(
        u_si=1.0,
        rho_si=998.2,
        nu_si=1.004e-6,
        length_si=0.05,
        fluid_preset="water",
    ),
    "benchmark_re100": EngineeringConfig(
        u_si=0.1516,
        rho_si=1.225,
        nu_si=1.516e-5,
        length_si=0.01,
        fluid_preset="benchmark_re100",
    ),
}


def sanitize_engineering_config(raw: dict[str, Any], current: EngineeringConfig) -> EngineeringConfig:
    """Parse and clamp SI parameters cleanly."""
    preset = str(raw.get("fluid_preset", current.fluid_preset))
    if "fluid_preset" in raw and preset in FLUID_PRESETS_SI and len(raw) == 1:
        return FLUID_PRESETS_SI[preset]

    u_si = float(raw.get("u_si", current.u_si))
    rho_si = float(raw.get("rho_si", current.rho_si))
    nu_si = float(raw.get("nu_si", current.nu_si))
    length_si = float(raw.get("length_si", current.length_si))

    return EngineeringConfig(
        u_si=max(1e-3, min(120.0, u_si)),
        rho_si=max(0.01, min(20000.0, rho_si)),
        nu_si=max(1e-7, min(1.0, nu_si)),
        length_si=max(1e-4, min(50.0, length_si)),
        fluid_preset=preset,
    )


def compute_unit_mapping(
    cfg: EngineeringConfig,
    *,
    char_length_cells: float,
    solver_name: str,
    ref_area_cells: float | None = None,
) -> UnitMapping:
    """Map SI physical parameters to stable lattice parameters and physical conversion scales."""
    is_3d = solver_name.endswith("_3d")
    L_lat = max(6.0, float(char_length_cells))
    re_target = (cfg.u_si * cfg.length_si) / max(cfg.nu_si, 1e-12)
    dx_m = cfg.length_si / L_lat
    q_dyn_si = 0.5 * cfg.rho_si * (cfg.u_si**2)
    ref_area_m2 = (
        max(1.0, float(ref_area_cells)) * (dx_m**2)
        if (is_3d and ref_area_cells is not None)
        else (cfg.length_si**2 if is_3d else 0.0)
    )
    force_units = "Н" if is_3d else "Н/м"

    if solver_name == "panel_2d":
        # Potential flow is inviscid (Re -> inf) and normalized to U_inf = 1.0
        u_lat = 1.0
        vel_scale = cfg.u_si
        dt_s = dx_m / max(cfg.u_si, 1e-9)
        return UnitMapping(
            re_target=round(re_target, 1),
            re_effective=round(re_target, 1),
            u_lat=u_lat,
            nu_lat=0.0,
            tau=0.5,
            mach_lattice=0.0,
            dx_m=dx_m,
            dt_s=dt_s,
            vel_scale=vel_scale,
            pressure_scale=q_dyn_si,  # Cp * q_dyn_si = delta_p [Pa]
            vorticity_scale=1.0 / max(dt_s, 1e-12),
            force_scale=q_dyn_si * cfg.length_si,
            q_dyn_si=q_dyn_si,
            stability_status="ok",
            stability_message="Потенциальный метод (невязкое обтекание, без ограничения по Re).",
            is_clamped=False,
        )

    if solver_name in ("stable_2d", "stable_3d"):
        u_lat = 1.2
        nu_lat_raw = (u_lat * L_lat) / max(re_target, 1.0)
        nu_min = 0.004 if is_3d else 0.002
        nu_max = 0.35
        is_clamped = nu_lat_raw < nu_min or nu_lat_raw > nu_max
        nu_lat = max(nu_min, min(nu_max, nu_lat_raw))
        re_eff = (u_lat * L_lat) / nu_lat
        vel_scale = cfg.u_si / u_lat
        dt_lat = 0.45 if is_3d else 0.55
        dt_s = (dx_m / max(vel_scale, 1e-12)) * dt_lat
        status = "warning" if is_clamped else "ok"
        msg = (
            f"Численная вязкость Stable Fluids ограничивает эффективное Re ≈ {re_eff:.0f} "
            f"(цель Re = {re_target:.0f}). Для точных сил используйте LBM."
            if is_clamped
            else f"Устойчивый режим Stable Fluids (Re = {re_eff:.0f}). Для эталонного Cd рекомендуется LBM."
        )
        return UnitMapping(
            re_target=round(re_target, 1),
            re_effective=round(re_eff, 1),
            u_lat=u_lat,
            nu_lat=nu_lat,
            tau=0.5,
            mach_lattice=0.0,
            dx_m=dx_m,
            dt_s=dt_s,
            vel_scale=vel_scale,
            pressure_scale=cfg.rho_si * (vel_scale**2),
            vorticity_scale=1.0 / max(dt_s, 1e-12),
            force_scale=cfg.rho_si * (vel_scale**2) * (dx_m**2 if is_3d else dx_m),
            q_dyn_si=q_dyn_si,
            stability_status=status,
            stability_message=msg,
            is_clamped=is_clamped,
            ref_area_m2=ref_area_m2,
            force_units=force_units,
        )

    # LBM D2Q9 / D3Q19 (BGK or Smagorinsky LES)
    is_les = solver_name in ("lbm_les_2d", "lbm_3d")
    nu_min = 0.0025 if is_les else 0.0055
    nu_max = 0.08

    # Pick safe low-Mach u_lat (0.075 nominal; bump up to 0.10 if high Re needs larger nu_lat)
    u_lat = 0.075
    nu_needed = (u_lat * L_lat) / max(re_target, 1.0)
    if nu_needed < nu_min:
        u_lat = min(0.10, max(0.075, (nu_min * re_target) / L_lat))
        nu_needed = (u_lat * L_lat) / max(re_target, 1.0)
    elif nu_needed > nu_max:
        u_lat = max(0.025, min(0.075, (nu_max * re_target) / L_lat))
        nu_needed = (u_lat * L_lat) / max(re_target, 1.0)

    is_clamped = nu_needed < nu_min or nu_needed > nu_max
    nu_lat = max(nu_min, min(nu_max, nu_needed))
    tau = 3.0 * nu_lat + 0.5
    re_eff = (u_lat * L_lat) / nu_lat
    mach_lat = u_lat * math.sqrt(3.0)

    vel_scale = cfg.u_si / u_lat
    dt_s = dx_m / max(vel_scale, 1e-12)
    pressure_scale = cfg.rho_si * (vel_scale**2)
    vorticity_scale = 1.0 / max(dt_s, 1e-12)
    force_scale = cfg.rho_si * (vel_scale**2) * (dx_m**2 if is_3d else dx_m)

    if is_clamped and nu_needed < nu_min:
        hint = (
            "Увеличьте разрешение сетки или используйте LBM + LES."
            if not is_les
            else "Увеличьте разрешение сетки для более точного разрешения погранслоя."
        )
        status = "warning"
        msg = (
            f"Целевое Re = {re_target:,.0f} превышает предел сетки: "
            f"вязкость ограничена (Re_сетки ≈ {re_eff:,.0f}, τ = {tau:.4f}). {hint}"
        )
    elif is_clamped and nu_needed > nu_max:
        status = "warning"
        msg = f"Очень низкое Re = {re_target:.1f}: τ ограничено сверху ({tau:.3f})."
    elif mach_lat > 0.22:
        status = "warning"
        msg = f"Высокое решёточное число Маха Ma = {mach_lat:.3f} (> 0.22)."
    else:
        status = "ok"
        msg = (
            f"Точное подобие Re = {re_eff:.1f}, Ma_реш = {mach_lat:.3f}, "
            f"τ = {tau:.4f} (устойчивый несжимаемый режим)."
        )

    return UnitMapping(
        re_target=round(re_target, 1),
        re_effective=round(re_eff, 1),
        u_lat=round(u_lat, 5),
        nu_lat=round(nu_lat, 6),
        tau=round(tau, 5),
        mach_lattice=round(mach_lat, 4),
        dx_m=dx_m,
        dt_s=dt_s,
        vel_scale=vel_scale,
        pressure_scale=pressure_scale,
        vorticity_scale=vorticity_scale,
        force_scale=force_scale,
        q_dyn_si=q_dyn_si,
        stability_status=status,
        stability_message=msg,
        is_clamped=is_clamped,
        ref_area_m2=ref_area_m2,
        force_units=force_units,
    )
