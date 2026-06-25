"""qafem -- adaptive quantum FEM with a posteriori error estimation for the 2D heat equation.

Phase 1 (this milestone) provides a runnable classical backward-Euler P1 heat solver, a
manufactured solution, and L2/H1 / L2(0,T;H1) error machinery.  Later phases add residual
estimators (Phase 2), the adaptive loop (Phase 3), and the quantum estimator layer (Phase 4-5).
See ``docs/PLAN.md``.
"""

from __future__ import annotations

__version__ = "0.1.0"

from qafem.problem import GaussianHotspot

__all__ = ["GaussianHotspot", "__version__"]
