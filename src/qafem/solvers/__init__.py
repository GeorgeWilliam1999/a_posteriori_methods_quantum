"""Linear-solver layer.

The time-stepper talks to a ``LinearSolver`` only through :mod:`qafem.solvers.base`, so the
classical solver (Phase 1) and the quantum VQLS / QLSP-emulator solvers (Phase 4) are swappable
without touching the FEM or estimator code.
"""

from __future__ import annotations

from qafem.solvers.base import FactorizedOperator, LinearSolver
from qafem.solvers.classical import ClassicalSolver

__all__ = ["ClassicalSolver", "FactorizedOperator", "LinearSolver"]
