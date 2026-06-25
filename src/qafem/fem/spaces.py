"""P1 finite-element function space and geometric helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from skfem import Basis, ElementTriP1, MeshTri

ScalarField = Callable[[NDArray[np.floating], NDArray[np.floating]], NDArray[np.floating]]


@dataclass(frozen=True)
class FunctionSpace:
    """A continuous P1 Lagrange space on a triangular mesh.

    Wraps a scikit-fem ``Basis`` plus the boundary-DoF set.  For P1 the DoFs are nodal values at
    mesh vertices, so interpolation of a smooth function is just point evaluation at the DoF
    locations.
    """

    mesh: MeshTri
    basis: Basis
    boundary_dofs: NDArray[np.integer]

    @classmethod
    def p1(cls, mesh: MeshTri, intorder: int = 4) -> "FunctionSpace":
        """Build a P1 space.  ``intorder`` sets the quadrature degree used for assembly and for
        error integrals; 4 over-integrates the smooth Gaussian source well."""
        basis = Basis(mesh, ElementTriP1(), intorder=intorder)
        boundary_dofs = basis.get_dofs().flatten()
        return cls(mesh=mesh, basis=basis, boundary_dofs=boundary_dofs)

    @property
    def n_dofs(self) -> int:
        return self.basis.N

    @property
    def doflocs(self) -> NDArray[np.floating]:
        """DoF coordinates, shape ``(2, N)``."""
        return self.basis.doflocs

    def interpolate(self, func: ScalarField) -> NDArray[np.floating]:
        """Nodal interpolant of ``func(x, y)`` (exact for P1 DoFs = point evaluation)."""
        x, y = self.doflocs
        return np.asarray(func(x, y), dtype=float)

    def boundary_values(self, func: ScalarField) -> NDArray[np.floating]:
        """Values of ``func`` at the boundary DoFs (Dirichlet data)."""
        x, y = self.doflocs[:, self.boundary_dofs]
        return np.asarray(func(x, y), dtype=float)


def element_diameters(mesh: MeshTri) -> NDArray[np.floating]:
    """Per-element diameter ``h_K`` = longest edge length, shape ``(nelems,)``."""
    p, t = mesh.p, mesh.t  # p: (2, nverts), t: (3, nelems)
    v = p[:, t]  # (2, 3, nelems)
    edges = [(0, 1), (1, 2), (2, 0)]
    lengths = np.stack([np.linalg.norm(v[:, a] - v[:, b], axis=0) for a, b in edges])
    return lengths.max(axis=0)


def mesh_size(mesh: MeshTri) -> float:
    """Maximum element diameter ``h`` over the mesh."""
    return float(element_diameters(mesh).max())
