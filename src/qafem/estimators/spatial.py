"""Spatial residual indicator η_{S,K} (Phase 2).

    η²_{S,K} = h_K² ‖ fⁿ − (uⁿ−uⁿ⁻¹)/Δtₙ ‖²_{L²(K)}
             + ½ Σ_{e⊂∂K interior} h_e ‖[[ κ ∂ₙuⁿ ]]‖²_{L²(e)}

Built from the forms in ``qafem.estimators.forms`` and the local matrices from
``qafem.fem.assembly.local_element_matrices`` (P1 ⇒ interior Laplacian term drops; only the data
residual and the normal-flux jump survive).  See ``docs/math.md`` §4-5.  Phase 2.
"""

from __future__ import annotations


def estimate_spatial(*args: object, **kwargs: object) -> object:
    raise NotImplementedError("Spatial indicator η_{S,K} is implemented in Phase 2 (see docstring).")
