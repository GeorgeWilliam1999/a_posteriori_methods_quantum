"""Element marking strategies (Phase 3).

Dörfler (bulk) marking: smallest set 𝓜 with Σ_{K∈𝓜} η²_K ≥ θ Σ_K η²_K.
Maximum marking: mark K with η_K ≥ θ max_K η_K.
Marked elements are refined via ``qafem.fem.mesh.refine_marked``.  Phase 3.
"""

from __future__ import annotations


def dorfler(*args: object, **kwargs: object) -> object:
    raise NotImplementedError("Dörfler marking is implemented in Phase 3 (see docstring).")


def maximum(*args: object, **kwargs: object) -> object:
    raise NotImplementedError("Maximum marking is implemented in Phase 3 (see docstring).")
