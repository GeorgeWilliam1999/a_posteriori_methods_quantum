"""Adaptive loop SOLVE -> ESTIMATE -> MARK -> REFINE (Phase 3).

``marking.py`` implements Dörfler (bulk) and maximum marking with parameter θ; ``loop.py`` drives
the full adaptive iteration, balancing the spatial and temporal indicators (refine the mesh only
where the spatial error dominates; otherwise shrink Δt).  See ``docs/PLAN.md`` Phase 3.
"""

from __future__ import annotations

__all__: list[str] = []
