"""Mesh creation and refinement on the unit square.

Phase 1 only needs uniform refinement.  Adaptive (marking-driven) refinement is added in Phase 3;
scikit-fem's ``MeshTri.refined(elements)`` already supports refining a marked subset (red-green-
blue), so the Phase-3 hook is a thin wrapper, stubbed here for visibility.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from skfem import MeshTri


def unit_square_mesh(n_refine: int = 0) -> MeshTri:
    """Triangulation of (0,1)^2.

    Parameters
    ----------
    n_refine:
        Number of uniform refinement passes applied to the 2-triangle base mesh.  Each pass
        halves the mesh size ``h`` (one triangle -> four).  ``n_refine=k`` gives ``h ~ 2**-k``.
    """
    mesh = MeshTri()  # unit square, 2 triangles
    if n_refine:
        mesh = mesh.refined(n_refine)
    return mesh


def refine_marked(mesh: MeshTri, marked: NDArray[np.integer]) -> MeshTri:
    """Refine only the marked elements (Phase 3 adaptive loop).

    scikit-fem performs conforming red-green-blue refinement so the result stays a valid
    triangulation.  Marking policy (Dorfler/maximum) lives in ``qafem.adaptivity``.
    """
    return mesh.refined(np.asarray(marked, dtype=np.int64))
