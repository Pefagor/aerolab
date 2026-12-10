"""Registry of available AeroLab physics solvers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.solvers.base import BaseSolver
from app.solvers.demo_gpu import DemoGpuSolver
from app.solvers.lbm_2d import Lbm2DSolver, LbmLes2DSolver
from app.solvers.lbm_3d import Lbm3DSolver
from app.solvers.panel_2d import Panel2DSolver
from app.solvers.stable_2d import StableFluids2DSolver
from app.solvers.stable_3d import StableFluids3DSolver


@dataclass(frozen=True)
class SolverDescriptor:
    """Catalog metadata displayed in the frontend solver selector."""

    name: str
    short_label: str
    label: str
    description: str
    dimension: int
    supports_brush: bool
    is_steady: bool
    cls: type[BaseSolver]


SELECTABLE_SOLVERS_2D: tuple[SolverDescriptor, ...] = (
    SolverDescriptor(
        name="lbm_2d",
        short_label="LBM BGK",
        label=Lbm2DSolver.label,
        description=Lbm2DSolver.description,
        dimension=2,
        supports_brush=True,
        is_steady=False,
        cls=Lbm2DSolver,
    ),
    SolverDescriptor(
        name="lbm_les_2d",
        short_label="LBM + LES",
        label=LbmLes2DSolver.label,
        description=LbmLes2DSolver.description,
        dimension=2,
        supports_brush=True,
        is_steady=False,
        cls=LbmLes2DSolver,
    ),
    SolverDescriptor(
        name="stable_2d",
        short_label="Stable Fluids",
        label=StableFluids2DSolver.label,
        description=StableFluids2DSolver.description,
        dimension=2,
        supports_brush=True,
        is_steady=False,
        cls=StableFluids2DSolver,
    ),
    SolverDescriptor(
        name="panel_2d",
        short_label="Панельный",
        label=Panel2DSolver.label,
        description=Panel2DSolver.description,
        dimension=2,
        supports_brush=False,
        is_steady=True,
        cls=Panel2DSolver,
    ),
)

SELECTABLE_SOLVERS_3D: tuple[SolverDescriptor, ...] = (
    SolverDescriptor(
        name="lbm_3d",
        short_label="3D LBM D3Q19",
        label=Lbm3DSolver.label,
        description=Lbm3DSolver.description,
        dimension=3,
        supports_brush=False,
        is_steady=False,
        cls=Lbm3DSolver,
    ),
    SolverDescriptor(
        name="stable_3d",
        short_label="3D Stable Fluids",
        label=StableFluids3DSolver.label,
        description=StableFluids3DSolver.description,
        dimension=3,
        supports_brush=False,
        is_steady=False,
        cls=StableFluids3DSolver,
    ),
)

SELECTABLE_SOLVERS: tuple[SolverDescriptor, ...] = (
    SELECTABLE_SOLVERS_2D + SELECTABLE_SOLVERS_3D
)

_SOLVER_MAP: dict[str, type[BaseSolver]] = {
    desc.name: desc.cls for desc in SELECTABLE_SOLVERS
}
_SOLVER_MAP["demo_gpu"] = DemoGpuSolver


def list_available_solvers() -> list[dict[str, Any]]:
    """Return serializable catalog of selectable 2D & 3D solvers for the UI."""
    return [
        {
            "name": d.name,
            "short_label": d.short_label,
            "label": d.label,
            "description": d.description,
            "dimension": d.dimension,
            "supports_brush": d.supports_brush,
            "is_steady": d.is_steady,
        }
        for d in SELECTABLE_SOLVERS
    ]


def create_solver(
    name: str,
    width: int = 384,
    height: int = 192,
    depth: int | None = None,
) -> BaseSolver:
    """Instantiate a 2D or 3D solver by registry name and perform quick GPU warm-up."""
    cls = _SOLVER_MAP.get(name, Lbm2DSolver)
    if cls.dimension == 3:
        nx = width if depth is not None else min(width, 96)
        ny = height if depth is not None else min(height, 48)
        nz = depth if depth is not None else ny
        solver: BaseSolver = cls(width=nx, height=ny, depth=nz)  # type: ignore[call-arg]
    else:
        solver = cls(width=width, height=height)

    if isinstance(solver, Lbm2DSolver):
        solver.step(substeps=12)
    elif isinstance(solver, StableFluids2DSolver):
        solver.step(substeps=2)
    elif isinstance(solver, Lbm3DSolver):
        solver.step(substeps=4)
    elif isinstance(solver, StableFluids3DSolver):
        solver.step(substeps=1)
    return solver
