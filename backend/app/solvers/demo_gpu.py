"""Stage 1 GPU test field generator using Taichi (Apple Metal / GPU / CPU).

Produces a real-time GPU-computed aerodynamic test flow (potential flow around a
cylinder combined with an advecting Kármán vortex street wake) to validate the
Taichi GPU -> Binary WebSocket -> 2D Canvas pipeline before Stage 2 LBM physics.
"""

import math
import time
from typing import Any

import numpy as np
import taichi as ti

from app.protocol import FIELD_IDS
from app.runtime import init_taichi
from app.solvers.base import BaseSolver, FieldData, FieldSpec


@ti.kernel
def _compute_demo_flow_kernel(
    speed_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    vort_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    press_buf: ti.types.ndarray(dtype=ti.f32, ndim=2),
    obstacle_buf: ti.types.ndarray(dtype=ti.i32, ndim=2),
    nx: ti.i32,
    ny: ti.i32,
    sim_time: ti.f32,
    flow_speed: ti.f32,
    vortex_strength: ti.f32,
    shedding_freq: ti.f32,
    cx: ti.f32,
    cy: ti.f32,
    radius: ti.f32,
):
    """Compute velocity magnitude, vorticity, and pressure on GPU.

    Buffer indexing uses display row-major layout ``(row, col)`` where
    ``row = ny - 1 - j`` so physics ``+y`` points upward on screen.
    """
    r2_cyl = radius * radius
    rho = 1.225  # kg/m^3 standard air density at sea level
    u_conv = ti.max(0.1, 0.82 * flow_speed)
    # Resolution-independent Kármán street spacing scaled to cylinder radius (lambda ~ 6.2 R / f)
    wavelength = ti.max(2.8 * radius, (6.2 * radius) / ti.max(0.3, shedding_freq))
    half_wave = 0.5 * wavelength
    travel = sim_time * u_conv * (0.55 * radius)

    for row, col in speed_buf:
        x = ti.cast(col, ti.f32) + 0.5
        y = ti.cast(ny - 1 - row, ti.f32) + 0.5

        if obstacle_buf[row, col] != 0:
            speed_buf[row, col] = 0.0
            vort_buf[row, col] = 0.0
            press_buf[row, col] = 0.0
            continue

        dx = x - cx
        dy = y - cy
        r2 = dx * dx + dy * dy
        r2_safe = ti.max(r2, r2_cyl * 1.02)
        r4_safe = r2_safe * r2_safe

        # Potential flow around a circular cylinder
        u = flow_speed * (1.0 - r2_cyl * (dx * dx - dy * dy) / r4_safe)
        v = flow_speed * (-2.0 * r2_cyl * dx * dy / r4_safe)

        # Smooth wake deficit behind cylinder
        wake_gate = 0.5 * (1.0 + ti.tanh((dx - 0.65 * radius) / (0.65 * radius)))
        wake_width = radius * (1.05 + 0.14 * ti.sqrt(ti.max(0.0, dx / radius)))
        wake_decay = ti.exp(-0.5 * (dy / wake_width) * (dy / wake_width))
        streamwise_fade = ti.exp(-ti.max(0.0, dx) / (16.0 * radius))
        u -= 0.42 * flow_speed * wake_gate * wake_decay * streamwise_fade

        # Advecting alternating Kármán vortex street (8 staggered Oseen vortices)
        vort = 0.0
        vortex_dp = 0.0
        phase = travel - ti.floor(travel / wavelength) * wavelength
        x_start = cx + 1.15 * radius

        for k in ti.static(range(8)):
            sign = 1.0 if (k % 2 == 0) else -1.0
            vx = x_start + phase + ti.cast(k, ti.f32) * half_wave - half_wave
            rel_x = vx - cx
            if rel_x > 0.4 * radius:
                vy = cy + sign * radius * (0.52 + 0.03 * (rel_x / radius))
                age = ti.max(0.0, (vx - x_start) / radius)
                sigma = radius * (0.48 + 0.055 * ti.sqrt(age + 0.25))
                sigma2 = sigma * sigma

                # Smooth birth/fade envelope so vortices emerge cleanly from cylinder
                birth = 0.5 * (1.0 + ti.tanh((rel_x - 1.1 * radius) / (0.55 * radius)))
                fade = ti.exp(-0.075 * age)
                gamma = sign * vortex_strength * flow_speed * radius * 2.4 * birth * fade

                rx = x - vx
                ry = y - vy
                d2 = rx * rx + ry * ry
                exp_term = ti.exp(-d2 / sigma2)

                # Lamb-Oseen tangential velocity contribution
                factor = gamma * (1.0 - exp_term) / (6.2831853 * (d2 + 0.15 * sigma2))
                u += -factor * ry
                v += factor * rx

                # Analytical vorticity & core pressure drop
                vort += (gamma / (3.14159265 * sigma2)) * exp_term
                vortex_dp += 0.35 * rho * (gamma / (6.2831853 * sigma)) ** 2 * exp_term

        # Subtle boundary layer shear vorticity near cylinder shoulders
        dist_surf = ti.sqrt(r2_safe) - radius
        if dist_surf < 0.8 * radius:
            bl = ti.exp(-dist_surf / (0.28 * radius))
            vort += -sign_y_shear(dy, radius) * 0.55 * (flow_speed / radius) * bl * (
                1.0 - 0.5 * wake_gate
            )

        speed = ti.sqrt(u * u + v * v)
        # Dynamic pressure perturbation relative to freestream (Pa)
        pressure = 0.5 * rho * (flow_speed * flow_speed - speed * speed) - vortex_dp

        speed_buf[row, col] = speed
        vort_buf[row, col] = vort
        press_buf[row, col] = pressure


@ti.func
def sign_y_shear(dy: ti.f32, radius: ti.f32) -> ti.f32:
    return ti.tanh(dy / (0.35 * radius))


@ti.kernel
def _quantize_u8_kernel(
    src: ti.types.ndarray(dtype=ti.f32, ndim=2),
    dst: ti.types.ndarray(dtype=ti.i32, ndim=2),
    min_val: ti.f32,
    inv_span: ti.f32,
):
    """Normalize scalar field to [0, 255] directly on GPU."""
    for row, col in src:
        norm = (src[row, col] - min_val) * inv_span
        clamped = ti.min(1.0, ti.max(0.0, norm))
        dst[row, col] = ti.cast(clamped * 255.0 + 0.5, ti.i32)


class DemoGpuSolver(BaseSolver):
    """Stage 1 GPU test field solver powered by Taichi."""

    name = "demo_gpu"
    label = "GPU Flow Benchmark (Stage 1)"
    description = (
        "Тестовый генератор аэродинамического поля на Taichi GPU "
        "(потенциальное обтекание цилиндра + вихревая дорожка) для проверки "
        "связки Apple Metal → Binary WebSocket → 2D Canvas."
    )
    dimension = 2
    supported_fields = (
        FieldSpec(
            name="speed",
            field_id=FIELD_IDS["speed"],
            label="Скорость |V|",
            units="м/с",
            default_colormap="turbo",
            diverging=False,
        ),
        FieldSpec(
            name="vorticity",
            field_id=FIELD_IDS["vorticity"],
            label="Завихрённость ω",
            units="1/с",
            default_colormap="rdbu",
            diverging=True,
        ),
        FieldSpec(
            name="pressure",
            field_id=FIELD_IDS["pressure"],
            label="Давление Δp",
            units="Па",
            default_colormap="viridis",
            diverging=True,
        ),
    )

    def __init__(self, width: int = 384, height: int = 192) -> None:
        init_taichi()
        super().__init__(width=width, height=height)
        self._flow_speed: float = 12.0
        self._vortex_strength: float = 1.0
        self._shedding_freq: float = 1.15
        self._dt: float = 1.0 / 60.0
        self._sim_time: float = 0.0

        self._cx_ratio: float = 0.27
        self._cy_ratio: float = 0.50
        self._radius_ratio: float = 0.115

        self._speed_nd: Any = None
        self._vort_nd: Any = None
        self._press_nd: Any = None
        self._obstacle_nd: Any = None
        self._quant_nd: Any = None
        self._obstacle_np: np.ndarray = np.zeros((height, width), dtype=np.uint8)

        self._allocate_buffers(width, height)
        self._build_default_cylinder()
        # Run one initial pass so fields are populated immediately before first step
        self.step(substeps=1)

    def _allocate_buffers(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        shape = (self.height, self.width)
        self._speed_nd = ti.ndarray(dtype=ti.f32, shape=shape)
        self._vort_nd = ti.ndarray(dtype=ti.f32, shape=shape)
        self._press_nd = ti.ndarray(dtype=ti.f32, shape=shape)
        self._obstacle_nd = ti.ndarray(dtype=ti.i32, shape=shape)
        self._quant_nd = ti.ndarray(dtype=ti.i32, shape=shape)

    def _build_default_cylinder(self) -> None:
        cx = self._cx_ratio * self.width
        cy = self._cy_ratio * self.height
        radius = self._radius_ratio * self.height

        rows = np.arange(self.height, dtype=np.float32)
        cols = np.arange(self.width, dtype=np.float32)
        x = cols[None, :] + 0.5
        y = (self.height - 1 - rows)[:, None] + 0.5
        mask = (((x - cx) ** 2 + (y - cy) ** 2) <= radius**2).astype(np.uint8)
        self.set_obstacle(mask)

    def reset(self) -> None:
        self.step_count = 0
        self._sim_time = 0.0
        self._build_default_cylinder()
        self.step(substeps=1)

    def resize(self, width: int, height: int) -> None:
        width = max(64, min(1024, int(width)))
        height = max(32, min(512, int(height)))
        if width == self.width and height == self.height:
            return
        self._allocate_buffers(width, height)
        self._build_default_cylinder()
        self.step(substeps=1)

    def set_obstacle(self, mask: np.ndarray) -> None:
        arr = np.asarray(mask, dtype=np.uint8)
        if arr.shape != (self.height, self.width):
            raise ValueError(
                f"Obstacle mask shape {arr.shape} does not match ({self.height}, {self.width})"
            )
        self._obstacle_np = (arr > 0).astype(np.uint8)
        self._obstacle_nd.from_numpy(self._obstacle_np.astype(np.int32))

    def get_obstacle_mask(self) -> np.ndarray:
        return self._obstacle_np

    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        if "flow_speed" in params:
            self._flow_speed = float(np.clip(float(params["flow_speed"]), 1.0, 40.0))
        if "vortex_strength" in params:
            self._vortex_strength = float(np.clip(float(params["vortex_strength"]), 0.0, 2.5))
        if "shedding_freq" in params:
            self._shedding_freq = float(np.clip(float(params["shedding_freq"]), 0.25, 3.5))
        if "radius_ratio" in params:
            new_r = float(np.clip(float(params["radius_ratio"]), 0.05, 0.24))
            if abs(new_r - self._radius_ratio) > 1e-4:
                self._radius_ratio = new_r
                self._build_default_cylinder()
        return self.get_params()

    def get_params(self) -> dict[str, Any]:
        return {
            "flow_speed": round(self._flow_speed, 3),
            "vortex_strength": round(self._vortex_strength, 3),
            "shedding_freq": round(self._shedding_freq, 3),
            "radius_ratio": round(self._radius_ratio, 3),
        }

    def step(self, substeps: int = 1) -> float:
        substeps = max(1, min(20, int(substeps)))
        cx = self._cx_ratio * self.width
        cy = self._cy_ratio * self.height
        radius = self._radius_ratio * self.height

        t0 = time.perf_counter()
        for _ in range(substeps):
            self._sim_time += self._dt
            self.step_count += 1
            _compute_demo_flow_kernel(
                self._speed_nd,
                self._vort_nd,
                self._press_nd,
                self._obstacle_nd,
                self.width,
                self.height,
                self._sim_time,
                self._flow_speed,
                self._vortex_strength,
                self._shedding_freq,
                cx,
                cy,
                radius,
            )
        ti.sync()
        return (time.perf_counter() - t0) * 1000.0

    def _field_buffer_and_bounds(self, field_name: str) -> tuple[Any, FieldSpec, float, float]:
        radius = self._radius_ratio * self.height
        u = self._flow_speed
        rho = 1.225

        if field_name == "vorticity":
            spec = self.supported_fields[1]
            vmax = max(0.5, 2.2 * (u / max(radius, 1.0)) * max(0.4, self._vortex_strength))
            return self._vort_nd, spec, -vmax, vmax
        if field_name == "pressure":
            spec = self.supported_fields[2]
            q_dyn = 0.5 * rho * u * u
            return self._press_nd, spec, -1.6 * q_dyn, 1.05 * q_dyn

        spec = self.supported_fields[0]
        return self._speed_nd, spec, 0.0, max(1.0, 2.15 * u)

    def get_field(self, field_name: str, *, as_float32: bool = False) -> FieldData:
        buf, spec, min_val, max_val = self._field_buffer_and_bounds(field_name)
        if as_float32:
            arr_f32 = buf.to_numpy().astype(np.float32, copy=False)
            return FieldData(
                field_name=spec.name,
                field_id=spec.field_id,
                units=spec.units,
                min_val=min_val,
                max_val=max_val,
                data_f32=arr_f32,
            )

        inv_span = 1.0 / max(max_val - min_val, 1e-6)
        _quantize_u8_kernel(buf, self._quant_nd, min_val, inv_span)
        ti.sync()
        arr_u8 = self._quant_nd.to_numpy().astype(np.uint8)
        return FieldData(
            field_name=spec.name,
            field_id=spec.field_id,
            units=spec.units,
            min_val=min_val,
            max_val=max_val,
            data_u8=arr_u8,
        )

    def get_metrics(self) -> dict[str, Any]:
        # Analytical reference values for the Stage 1 benchmark display
        q_dyn = 0.5 * 1.225 * (self._flow_speed**2)
        return {
            "sim_time_s": round(self._sim_time, 3),
            "dynamic_pressure_pa": round(q_dyn, 2),
            "cells": self.width * self.height,
        }

    def probe(self, x: int, y: int) -> dict[str, Any]:
        col = int(np.clip(x, 0, self.width - 1))
        row = int(np.clip(y, 0, self.height - 1))
        is_solid = bool(self._obstacle_np[row, col])
        # Direct scalar lookup via small slice or numpy copy — keep fast
        speed = float(self._speed_nd[row, col])
        vort = float(self._vort_nd[row, col])
        press = float(self._press_nd[row, col])
        if not math.isfinite(speed):
            speed = 0.0
        return {
            "x": col,
            "y": row,
            "phys_y": self.height - 1 - row,
            "is_solid": is_solid,
            "speed": round(speed, 3),
            "vorticity": round(vort, 4),
            "pressure": round(press, 2),
        }
