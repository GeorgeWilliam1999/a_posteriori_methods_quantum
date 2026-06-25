"""Assembly of the FEM operators for the heat equation.

Global operators (mass ``M``, stiffness ``K``, load ``F``) come from scikit-fem's well-tested
assembly.  We *also* expose the **local element matrices** ``M_K``, ``K_K`` (Phase-4 quantum
reformulation needs explicit, sparse, local matrices to feed FABLE block-encodings -- see
``docs/math.md`` §5).  The local P1 matrices are computed analytically and cross-checked against
the global assembly in the tests, so the two definitions are guaranteed consistent.

Canonical bilinear forms live here so classical assembly and the (Phase-2) estimator algebra share
one definition.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from skfem import BilinearForm, LinearForm
from skfem.helpers import dot, grad

from qafem.fem.spaces import FunctionSpace

ScalarField = Callable[[NDArray[np.floating], NDArray[np.floating]], NDArray[np.floating]]


# --- canonical forms (single source) -------------------------------------------------
@BilinearForm
def _mass_form(u, v, w):  # type: ignore[no-untyped-def]
    return u * v


def _stiffness_form(kappa: float) -> BilinearForm:
    @BilinearForm
    def form(u, v, w):  # type: ignore[no-untyped-def]
        return kappa * dot(grad(u), grad(v))

    return form


def _load_form(func: ScalarField) -> LinearForm:
    @LinearForm
    def form(v, w):  # type: ignore[no-untyped-def]
        return func(w.x[0], w.x[1]) * v

    return form


# --- global assembly -----------------------------------------------------------------
def assemble_mass(space: FunctionSpace) -> sp.csr_matrix:
    """Mass matrix ``M_ij = ∫ φ_i φ_j``."""
    return _mass_form.assemble(space.basis).tocsr()


def assemble_stiffness(space: FunctionSpace, kappa: float = 1.0) -> sp.csr_matrix:
    """Stiffness matrix ``K_ij = ∫ κ ∇φ_i · ∇φ_j``."""
    return _stiffness_form(kappa).assemble(space.basis).tocsr()


def assemble_load(space: FunctionSpace, func: ScalarField) -> NDArray[np.floating]:
    """Load vector ``F_i = ∫ f φ_i`` for a spatial field ``func(x, y)`` (time already bound)."""
    return _load_form(func).assemble(space.basis)


# --- local element matrices (explicit, for the quantum reformulation) ----------------
@dataclass(frozen=True)
class LocalElementMatrices:
    """Per-element P1 matrices and connectivity.

    Attributes
    ----------
    mass, stiffness:
        Arrays of shape ``(nelems, 3, 3)`` -- the local ``M_K`` and ``K_K``.
    dofs:
        Global DoF index of each local node, shape ``(nelems, 3)``; the local matrices are
        expressed in this ordering.
    areas:
        Element areas, shape ``(nelems,)``.
    """

    mass: NDArray[np.floating]
    stiffness: NDArray[np.floating]
    dofs: NDArray[np.integer]
    areas: NDArray[np.floating]

    def scatter(self, local: NDArray[np.floating], n_dofs: int) -> sp.csr_matrix:
        """Assemble a global matrix from per-element blocks ``local`` of shape ``(nelems,3,3)``.

        Used in tests to verify the local matrices reproduce the global assembly, and by the
        Phase-2/4 estimators to act with single-element operators.
        """
        rows = np.repeat(self.dofs, 3, axis=1).reshape(-1)  # i index
        cols = np.tile(self.dofs, (1, 3)).reshape(-1)  # j index
        data = local.reshape(-1)
        return sp.coo_matrix((data, (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()


def local_element_matrices(space: FunctionSpace, kappa: float = 1.0) -> LocalElementMatrices:
    """Analytic P1 local mass/stiffness matrices, consistent with the global assembly.

    For a triangle with vertices taken from the basis DoF locations (so the ordering matches
    ``basis.element_dofs``):

        M_K = (area/12) * [[2,1,1],[1,2,1],[1,1,2]]
        K_K[i,j] = κ * (b_i b_j + c_i c_j) / (4*area),
            b = (y1-y2, y2-y0, y0-y1),  c = (x2-x1, x0-x2, x1-x0)
    """
    ed = space.basis.element_dofs  # (3, nelems)
    coords = space.doflocs[:, ed]  # (2, 3, nelems)
    x = coords[0]  # (3, nelems)
    y = coords[1]
    x0, x1, x2 = x
    y0, y1, y2 = y

    # signed area via the cross product of two edges
    area = 0.5 * ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
    area = np.abs(area)

    # local mass: (area/12) * [[2,1,1],[1,2,1],[1,1,2]]
    base_mass = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]])
    mass = (area[:, None, None] / 12.0) * base_mass[None]

    # local stiffness from linear-basis gradient coefficients
    b = np.stack([y1 - y2, y2 - y0, y0 - y1])  # (3, nelems)
    c = np.stack([x2 - x1, x0 - x2, x1 - x0])  # (3, nelems)
    # K_K[i,j] = kappa*(b_i b_j + c_i c_j)/(4 area)
    bb = np.einsum("ik,jk->kij", b, b)
    cc = np.einsum("ik,jk->kij", c, c)
    stiffness = kappa * (bb + cc) / (4.0 * area)[:, None, None]

    return LocalElementMatrices(
        mass=mass,
        stiffness=stiffness,
        dofs=ed.T.copy(),
        areas=area,
    )
