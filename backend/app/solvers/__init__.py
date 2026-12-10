"""Aerodynamics solvers package."""

from app.solvers.base import BaseSolver, FieldData, FieldSpec
from app.solvers.demo_gpu import DemoGpuSolver

__all__ = ["BaseSolver", "DemoGpuSolver", "FieldData", "FieldSpec"]
