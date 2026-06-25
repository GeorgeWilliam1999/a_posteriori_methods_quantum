"""Emulated quantum linear-system solver (ideal, noiseless QLSA output).

A noiseless quantum linear-system algorithm (HHL / QSVT inversion / VQLS at optimum) returns the
normalised state ``|u> = A^{-1}b / ||A^{-1}b||`` together with an estimate of the norm.  We *emulate*
that ideal output classically (``x = A^{-1}b``) so the whole backward-Euler loop can be run with a
"quantum" solver and shown to reproduce the classical result bit-for-bit -- the correctness baseline
on top of which the quantum *estimator* (the project's actual novelty) operates.

Implements the :class:`qafem.solvers.base.LinearSolver` protocol, so it drops into
``BackwardEulerHeat`` unchanged.  The genuine quantum cost (``poly(log N, kappa, 1/eps)`` for the
solve; per-form shot cost for the estimator) is discussed in ``docs/PLAN.md`` and the notebooks --
this class deliberately does *not* fake that cost, it only stands in for the ideal state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray


@dataclass
class _IdealQLSAHandle:
    lu: spla.SuperLU

    def solve(self, b: NDArray[np.floating]) -> NDArray[np.floating]:
        # ideal |u> would be this vector normalised; for the LinearSolver contract we return the
        # unnormalised solution (the norm an amplitude-estimation step would recover separately).
        return self.lu.solve(np.asarray(b, dtype=float))


class EmulatedQLSASolver:
    """Stand-in for an ideal QLSA, exposing the same interface as :class:`ClassicalSolver`."""

    def prepare(self, A: sp.spmatrix) -> _IdealQLSAHandle:
        return _IdealQLSAHandle(lu=spla.splu(sp.csc_matrix(A)))
