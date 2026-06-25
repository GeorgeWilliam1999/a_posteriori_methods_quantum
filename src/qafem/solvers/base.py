"""Solver interface shared by the classical and (Phase-4) quantum back-ends.

Backward Euler with a *constant* time step re-uses the same operator ``A = M/Δt + K`` at every
step, so the interface separates a one-off ``prepare(A)`` (classical: factorize; quantum: build the
block-encoding once) from a per-step ``solve(b)``.  This mirrors the parabolic cost structure: the
expensive operator set-up is amortised across the time loop, while each step pays only the solve.

`[Δ-PARABOLIC]` Maxwell solves a single system; here ``prepare`` is amortised over many steps.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray


@runtime_checkable
class FactorizedOperator(Protocol):
    """A prepared operator that can solve ``A x = b`` for many right-hand sides."""

    def solve(self, b: NDArray[np.floating]) -> NDArray[np.floating]: ...


@runtime_checkable
class LinearSolver(Protocol):
    """Strategy for solving the SPD system ``A x = b``.

    Phase-4 quantum solvers (VQLS, QLSP emulator) implement this same protocol, additionally
    exposing the solution as an amplitude-encoded state plus an estimate of ``‖x‖`` (used by the
    quantum estimator's expectation values).
    """

    def prepare(self, A: sp.spmatrix) -> FactorizedOperator: ...
