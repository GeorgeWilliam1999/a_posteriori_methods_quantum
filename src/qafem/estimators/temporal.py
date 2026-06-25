"""Temporal indicator η_T (Phase 2).

    η²_{T,n} ∝ Δtₙ ‖∇(uⁿ−uⁿ⁻¹)‖²_{L²(Ω)} = Δtₙ (uⁿ−uⁿ⁻¹)ᵀ K (uⁿ−uⁿ⁻¹)

i.e. the same three quadratic forms (same-state ×2 and cross-state) as the spatial indicator, with
B = K.  See ``docs/math.md`` §4-5.  Phase 2.
"""

from __future__ import annotations


def estimate_temporal(*args: object, **kwargs: object) -> object:
    raise NotImplementedError("Temporal indicator η_T is implemented in Phase 2 (see docstring).")
