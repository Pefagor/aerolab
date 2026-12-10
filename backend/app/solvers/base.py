"""Abstract solver contract shared across all 2D/3D AeroLab physics methods.

Coordinate & array layout convention:
- Physics coordinates: ``i in [0, width-1]`` (left -> right), ``j in [0, height-1]``
  (bottom -> top, standard right-handed Cartesian).
- Display / exported 2D arrays returned by ``get_field`` and ``get_obstacle_mask``:
  C-contiguous row-major arrays of shape ``(height, width)`` where row ``0`` is
  the top of the viewport (``j = height - 1``) and row ``height - 1`` is the bottom
  (``j = 0``), ready for direct Canvas ``ImageData`` rendering without CPU flips.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FieldSpec:
    """Metadata describing a scalar field exposed by a solver."""

    name: str
    field_id: int
    label: str
    units: str
    default_colormap: str
    diverging: bool = False


@dataclass(frozen=True)
class FieldData:
    """Rendered scalar field slice plus physical value bounds."""

    field_name: str
    field_id: int
    units: str
    min_val: float
    max_val: float
    data_u8: np.ndarray | None = None
    data_f32: np.ndarray | None = None


class BaseSolver(ABC):
    """Unified interface implemented by every AeroLab solver."""

    name: str = "base"
    label: str = "Base Solver"
    description: str = ""
    dimension: int = 2
    supports_brush: bool = False
    supports_presets: bool = False
    is_steady: bool = False
    default_substeps: int = 1
    supported_fields: tuple[FieldSpec, ...] = ()

    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.step_count = 0

    @abstractmethod
    def reset(self) -> None:
        """Reset simulation fields and step counter."""

    @abstractmethod
    def resize(self, width: int, height: int) -> None:
        """Resize the computational domain and reinitialize buffers."""

    @abstractmethod
    def step(self, substeps: int = 1) -> float:
        """Advance the simulation by ``substeps`` iterations.

        Returns GPU/CPU compute wall time in milliseconds.
        """

    @abstractmethod
    def set_obstacle(self, mask: np.ndarray) -> None:
        """Update the solid obstacle mask (shape ``(height, width)``, uint8 0/1)."""

    @abstractmethod
    def get_obstacle_mask(self) -> np.ndarray:
        """Return display-oriented solid obstacle mask (shape ``(height, width)``, uint8)."""

    @abstractmethod
    def set_params(self, params: dict[str, Any]) -> dict[str, Any]:
        """Update solver parameters and return the sanitized active parameter dict."""

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Return the current solver parameter dictionary."""

    @abstractmethod
    def get_field(self, field_name: str, *, as_float32: bool = False) -> FieldData:
        """Extract a 2D scalar field for visualization or analysis."""

    @abstractmethod
    def get_metrics(self) -> dict[str, Any]:
        """Return diagnostic/aerodynamic metrics for the current state."""

    @abstractmethod
    def probe(self, x: int, y: int) -> dict[str, Any]:
        """Sample exact field quantities at display coordinates ``(x, y)``."""

    def get_info(self) -> dict[str, Any]:
        """Return static and current solver metadata for UI handshake."""
        return {
            "name": self.name,
            "label": self.label,
            "description": self.description,
            "dimension": self.dimension,
            "supports_brush": self.supports_brush,
            "supports_presets": self.supports_presets,
            "is_steady": self.is_steady,
            "default_substeps": self.default_substeps,
            "width": self.width,
            "height": self.height,
            "fields": [
                {
                    "name": f.name,
                    "field_id": f.field_id,
                    "label": f.label,
                    "units": f.units,
                    "default_colormap": f.default_colormap,
                    "diverging": f.diverging,
                }
                for f in self.supported_fields
            ],
        }
