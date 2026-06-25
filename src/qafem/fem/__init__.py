"""FEM backend (scikit-fem).

This subpackage is the *only* place the FEM library is touched.  Everything downstream consumes
plain ``scipy.sparse`` matrices and numpy vectors, so swapping scikit-fem for DOLFINx (see
``docs/PLAN.md`` §0) is contained here.
"""

from __future__ import annotations

from qafem.fem.assembly import (
    LocalElementMatrices,
    assemble_load,
    assemble_mass,
    assemble_stiffness,
    local_element_matrices,
)
from qafem.fem.mesh import unit_square_mesh
from qafem.fem.spaces import FunctionSpace

__all__ = [
    "FunctionSpace",
    "LocalElementMatrices",
    "assemble_load",
    "assemble_mass",
    "assemble_stiffness",
    "local_element_matrices",
    "unit_square_mesh",
]
