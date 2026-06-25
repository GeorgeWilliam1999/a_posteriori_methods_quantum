"""Temporal a posteriori indicator (backward Euler).

    eta_{T,n}^2 = Dt_n || grad(u_h^n - u_h^{n-1}) ||_{L2(Omega)}^2
                = Dt_n (u^n - u^{n-1})^T K (u^n - u^{n-1})

This is the energy of the time increment: it measures how much the solution moved this step, which is
the error the implicit time discretisation commits.  Globally eta_T^2 = sum_n eta_{T,n}^2.

Like the spatial indicator it is purely a posteriori (computed from u_h and K only).  It is a sum of
the same quadratic forms (same-state x2 and cross-state) with B = K, so the quantum reformulation is
the one in ``qafem.estimators.forms`` with the global stiffness.  See ``docs/math.md`` Sec.4-5.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]


def temporal_indicator_sq(u_n: FloatArray, u_prev: FloatArray, dt: float, K: sp.spmatrix) -> float:
    """``eta_{T,n}^2 = Dt (u^n - u^{n-1})^T K (u^n - u^{n-1})``."""
    d = u_n - u_prev
    return float(dt * (d @ (K @ d)))
