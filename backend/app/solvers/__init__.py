"""Aerodynamics solvers package."""

from app.solvers.base import BaseSolver, FieldData, FieldSpec
from app.solvers.demo_gpu import DemoGpuSolver
from app.solvers.lbm_2d import Lbm2DSolver, LbmLes2DSolver
from app.solvers.panel_2d import Panel2DSolver
from app.solvers.registry import create_solver, list_available_solvers
from app.solvers.stable_2d import StableFluids2DSolver

__all__ = [
    "BaseSolver",
    "DemoGpuSolver",
    "FieldData",
    "FieldSpec",
    "Lbm2DSolver",
    "LbmLes2DSolver",
    "Panel2DSolver",
    "StableFluids2DSolver",
    "create_solver",
    "list_available_solvers",
]
