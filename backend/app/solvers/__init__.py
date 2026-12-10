"""Aerodynamics solvers package."""

from app.solvers.base import BaseSolver, FieldData, FieldSpec
from app.solvers.demo_gpu import DemoGpuSolver
from app.solvers.lbm_2d import Lbm2DSolver

__all__ = ["BaseSolver", "DemoGpuSolver", "FieldData", "FieldSpec", "Lbm2DSolver"]
