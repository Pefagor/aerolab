"""2D and 3D obstacle geometry generators and voxelizers for AeroLab."""

from app.geometry.shapes_2d import (
    PresetConfig,
    apply_brush_stroke,
    build_preset_mask,
    generate_naca4_polygon,
    rasterize_polygon,
)

__all__ = [
    "PresetConfig",
    "apply_brush_stroke",
    "build_preset_mask",
    "generate_naca4_polygon",
    "rasterize_polygon",
]
