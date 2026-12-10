"""Taichi runtime initialization and hardware backend discovery."""

from __future__ import annotations

import os
import platform
import sys
import warnings
from dataclasses import dataclass

import taichi as ti


@dataclass(frozen=True)
class RuntimeInfo:
    """Metadata describing the initialized Taichi compute backend."""

    arch: str
    device_label: str
    taichi_version: str
    python_version: str
    machine: str
    is_gpu: bool


_runtime_info: RuntimeInfo | None = None


def _arch_label(arch_name: str) -> tuple[str, bool]:
    mapping = {
        "metal": ("Apple Metal GPU", True),
        "cuda": ("NVIDIA CUDA GPU", True),
        "vulkan": ("Vulkan GPU", True),
        "opengl": ("OpenGL GPU", True),
        "dx11": ("DirectX 11 GPU", True),
        "cpu": ("CPU (LLVM)", False),
        "arm64": ("CPU (ARM64)", False),
        "x64": ("CPU (x64)", False),
    }
    return mapping.get(arch_name, (arch_name.upper(), False))


def init_taichi(preferred_arch: str | None = None) -> RuntimeInfo:
    """Initialize Taichi once for the process and return backend info.

    The target architecture can be overridden via ``AEROLAB_ARCH``
    (``auto``, ``metal``, ``cuda``, ``vulkan``, ``cpu``).
    """
    global _runtime_info
    if _runtime_info is not None:
        return _runtime_info

    warnings.filterwarnings(
        "ignore",
        category=SyntaxWarning,
        module=r"taichi\.tools\.image",
    )

    arch_pref = (preferred_arch or os.environ.get("AEROLAB_ARCH", "auto")).strip().lower()

    arch_map = {
        "metal": ti.metal,
        "cuda": ti.cuda,
        "vulkan": ti.vulkan,
        "cpu": ti.cpu,
    }

    if arch_pref in arch_map:
        selected = arch_map[arch_pref]
    elif sys.platform == "darwin" and platform.machine() == "arm64":
        selected = ti.metal
    else:
        selected = ti.gpu

    try:
        ti.init(arch=selected, default_fp=ti.f32, log_level=ti.ERROR)
    except Exception:
        ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.ERROR)

    active_arch = str(ti.lang.impl.current_cfg().arch).split(".")[-1].lower()
    device_label, is_gpu = _arch_label(active_arch)

    _runtime_info = RuntimeInfo(
        arch=active_arch,
        device_label=device_label,
        taichi_version=".".join(str(x) for x in ti.__version__),
        python_version=platform.python_version(),
        machine=platform.machine(),
        is_gpu=is_gpu,
    )
    return _runtime_info


def get_runtime_info() -> RuntimeInfo:
    """Return initialized runtime info, initializing Taichi if needed."""
    return init_taichi()
