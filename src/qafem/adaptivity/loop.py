"""Adaptive SOLVE -> ESTIMATE -> MARK -> REFINE loop (Phase 3).

Drives the space-time adaptive iteration: at each step solve, estimate η_{S,K} and η_T, decide
whether the dominant error is spatial (mark + refine the mesh) or temporal (shrink Δt), and repeat.
Produces the adaptive-vs-uniform convergence data for the Phase-3 figure.  Phase 3.
"""

from __future__ import annotations


def run_adaptive(*args: object, **kwargs: object) -> object:
    raise NotImplementedError("Adaptive loop is implemented in Phase 3 (see docstring).")
