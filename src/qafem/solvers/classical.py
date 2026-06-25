"""Classical direct solver: sparse LU factorization (SPD operator).

This is the Phase-1 reference back-end and the ground truth the Phase-4 quantum emulator is checked
against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray


@dataclass
class _LUOperator:
    lu: spla.SuperLU

    def solve(self, b: NDArray[np.floating]) -> NDArray[np.floating]:
        return self.lu.solve(np.asarray(b, dtype=float))


class ClassicalSolver:
    """Factorize once with ``splu``; reuse for every backward-Euler step."""

    def prepare(self, A: sp.spmatrix) -> _LUOperator:
        return _LUOperator(lu=spla.splu(sp.csc_matrix(A)))
