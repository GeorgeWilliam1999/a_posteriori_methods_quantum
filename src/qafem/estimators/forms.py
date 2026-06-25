"""Single source of the a posteriori indicator *algebra* (Phase 2).

Every term of the spatial/temporal indicators is a bilinear / linear / constant form in the
coefficient vectors ``uⁿ`` and ``uⁿ⁻¹`` (see ``docs/math.md`` §5).  Expressing them *once* here is
what lets the classical evaluator and the quantum (FABLE block-encoded Hadamard-test) evaluator
share identical algebra -- the Phase-4 correctness check is "quantum reproduces this, exactly".

Term taxonomy (B is a local sparse matrix: M_K, K_K, or the rank-1 edge form G_e):
    quadratic same-state   :  uⁿ† B uⁿ
    quadratic cross-state  :  (uⁿ⁻¹)† B uⁿ           [Δ-PARABOLIC: previous-step coupling]
    linear                 :  (Fⁿ)† uⁿ
    constant               :  ∫ (fⁿ)² , ‖Fⁿ‖

The classical implementations below are deliberately thin numpy contractions; the quantum layer
(Phase 4) will provide the *same* signatures backed by ``(1/α)·Re⟨ψ|B̂|ψ′⟩`` estimates so the two are
drop-in swappable behind the estimator.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

Vector = NDArray[np.floating]


def quadratic(u: Vector, B: sp.spmatrix) -> float:
    """uᵀ B u  (same-state quadratic form)."""
    return float(u @ (B @ u))


def cross(u_prev: Vector, u: Vector, B: sp.spmatrix) -> float:
    """u_prevᵀ B u  (cross-state quadratic form; the parabolic carry-over term)."""
    return float(u_prev @ (B @ u))


def linear(F: Vector, u: Vector) -> float:
    """Fᵀ u  (linear form)."""
    return float(F @ u)


# Phase 2 will add: edge_jump_form(...) -> rank-1 G_e per interior edge,
# element_residual_form(...) -> assembles η²_{S,K} from the terms above + data constant,
# wired through estimators/spatial.py and estimators/temporal.py.
