"""Residual-based a posteriori error estimators (Phase 2+).

``forms.py`` is the *single* algebraic definition of the indicator terms, shared by the classical
evaluator (Phase 2) and the quantum block-encoded evaluator (Phase 4).  ``spatial.py`` and
``temporal.py`` assemble the two indicators from those forms.  See ``docs/math.md`` §4-5.
"""

from __future__ import annotations

__all__: list[str] = []
