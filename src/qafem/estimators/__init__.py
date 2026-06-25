"""Residual-based a posteriori error estimators (Phase 2).

``forms.py`` is the single algebraic definition of the indicator terms (quadratic / cross / linear),
shared by the classical evaluator and the quantum block-encoded evaluator.  ``spatial.py`` and
``temporal.py`` assemble the two indicators; ``study.py`` runs the reliability/efficiency study.
See ``docs/math.md`` Sec.4-5.
"""

from __future__ import annotations

from qafem.estimators.forms import cross, linear, quadratic
from qafem.estimators.spatial import (
    assemble_global_spatial_sq,
    data_oscillation_sq,
    global_spatial_forms,
    jump_matrix,
    spatial_indicator_sq,
)
from qafem.estimators.study import (
    EffectivityPoint,
    IndicatorAccumulator,
    effectivity_study,
)
from qafem.estimators.temporal import temporal_indicator_sq

__all__ = [
    "EffectivityPoint",
    "IndicatorAccumulator",
    "assemble_global_spatial_sq",
    "cross",
    "data_oscillation_sq",
    "effectivity_study",
    "global_spatial_forms",
    "jump_matrix",
    "linear",
    "quadratic",
    "spatial_indicator_sq",
    "temporal_indicator_sq",
]
