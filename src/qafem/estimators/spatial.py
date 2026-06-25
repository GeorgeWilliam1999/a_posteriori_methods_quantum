"""Spatial residual a posteriori indicator (Verfurth-style), backward-Euler P1.

This is a *genuine* a posteriori estimator: it is computed from the discrete solution ``u_h`` and the
known data ``f`` alone -- the exact solution never enters.  For P1 the interior Laplacian term drops
(``div(kappa grad u_h) = 0`` inside each element), leaving the data residual and the normal-flux jump:

    eta_{S,K}^2 = h_K^2 || f^n - (u_h^n - u_h^{n-1})/Dt ||_{L2(K)}^2
                + (1/2) sum_{e in dK, interior} h_e || [[ kappa d_n u_h^n ]] ||_{L2(e)}^2

Global per step: eta_{S,n}^2 = sum_K eta_{S,K}^2.

Two equivalent implementations are provided and cross-checked in the tests:
  * :func:`spatial_indicator_sq` -- direct quadrature + flux jumps (the reference);
  * :func:`spatial_indicator_terms` / :func:`assemble_spatial_sq` -- the bilinear/linear/constant
    *form expansion* that the quantum estimator evaluates (``docs/math.md`` Sec.5), recombined through a
    pluggable evaluator so the classical and quantum back-ends share one algebra.

See ``docs/math.md`` Sec.4-5 and ``docs/PLAN.md`` Phase 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from qafem.fem.spaces import FunctionSpace, element_diameters
from qafem.problem import GaussianHotspot

FloatArray = NDArray[np.floating]


# --- geometry helpers ----------------------------------------------------------------
def element_gradients(space: FunctionSpace, u: FloatArray) -> FloatArray:
    """Constant per-element gradient of a P1 field, shape ``(nelems, 2)``."""
    g = np.asarray(space.basis.interpolate(u).grad)  # (2, nelems, nqp), constant in nqp for P1
    return np.ascontiguousarray(g[:, :, 0].T)


@dataclass(frozen=True)
class _InteriorFacets:
    kp: NDArray[np.integer]  # element on the '+' side
    km: NDArray[np.integer]  # element on the '-' side
    h_e: FloatArray  # edge length
    normal: FloatArray  # unit normal, shape (2, n_int)


def interior_facets(space: FunctionSpace) -> _InteriorFacets:
    mesh = space.mesh
    interior = mesh.f2t[1] >= 0
    fac = mesh.facets[:, interior]
    v1, v2 = mesh.p[:, fac[0]], mesh.p[:, fac[1]]
    edge = v2 - v1
    h_e = np.linalg.norm(edge, axis=0)
    normal = np.stack([edge[1], -edge[0]]) / h_e
    return _InteriorFacets(kp=mesh.f2t[0, interior], km=mesh.f2t[1, interior], h_e=h_e, normal=normal)


# --- direct (reference) estimator ----------------------------------------------------
def element_residual_sq(
    space: FunctionSpace, problem: GaussianHotspot, u_n: FloatArray, u_prev: FloatArray,
    t_n: float, dt: float,
) -> FloatArray:
    """``h_K^2 || f^n - (u^n - u^{n-1})/Dt ||_{L2(K)}^2`` per element (direct quadrature)."""
    b = space.basis
    w = (u_n - u_prev) / dt
    w_qp = np.asarray(b.interpolate(w))  # (nelems, nqp)
    x = np.asarray(b.global_coordinates())  # (2, nelems, nqp)
    f_qp = problem.source(x[0], x[1], t_n)
    int_r2 = np.sum((f_qp - w_qp) ** 2 * b.dx, axis=1)
    return element_diameters(space.mesh) ** 2 * int_r2


def flux_jump_sq(space: FunctionSpace, u_n: FloatArray, kappa: float) -> FloatArray:
    """Edge-jump contribution ``(1/2) sum_e h_e ||[[kappa d_n u]]||^2`` distributed to each element."""
    fac = interior_facets(space)
    g = element_gradients(space, u_n)  # (nelems, 2)
    jump = kappa * np.einsum("ed,de->e", g[fac.kp] - g[fac.km], fac.normal)  # constant on e (P1)
    edge_term = fac.h_e**2 * jump**2  # h_e * ||[[.]]||^2_{L2(e)} = h_e * (h_e jump^2)
    out = np.zeros(space.mesh.t.shape[1])
    np.add.at(out, fac.kp, 0.5 * edge_term)
    np.add.at(out, fac.km, 0.5 * edge_term)
    return out


def spatial_indicator_sq(
    space: FunctionSpace, problem: GaussianHotspot, u_n: FloatArray, u_prev: FloatArray,
    t_n: float, dt: float, kappa: float,
) -> FloatArray:
    """Per-element ``eta_{S,K}^2`` (the reference a posteriori indicator)."""
    return element_residual_sq(space, problem, u_n, u_prev, t_n, dt) + flux_jump_sq(space, u_n, kappa)


# --- form expansion (the bridge to the quantum estimator) ----------------------------
def jump_matrix(space: FunctionSpace, kappa: float) -> tuple[sp.csr_matrix, FloatArray]:
    """Linear jump operator ``J`` (rows = interior edges) with ``(J u)_e = [[kappa d_n u_h]]_e``,
    and the edge lengths ``h_e``.  For P1 the jump is constant on each edge, so it is exactly linear
    in the nodal values -- the basis of the rank-1 quadratic edge forms ``u^T G_e u``."""
    b = space.basis
    fac = interior_facets(space)
    n_int = fac.h_e.size
    # constant per-element gradients of each local basis function: d phi_i | _K  (2, nelems)
    gphi = [np.asarray(b.basis[i][0].grad)[:, :, 0] for i in range(3)]
    ed = space.basis.element_dofs  # (3, nelems)
    rows, cols, data = [], [], []
    for i in range(3):
        cp = kappa * np.einsum("de,de->e", gphi[i][:, fac.kp], fac.normal)  # +side contribution
        cm = -kappa * np.einsum("de,de->e", gphi[i][:, fac.km], fac.normal)
        rows += [np.arange(n_int), np.arange(n_int)]
        cols += [ed[i, fac.kp], ed[i, fac.km]]
        data += [cp, cm]
    J = sp.coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_int, space.n_dofs),
    ).tocsr()
    return J, fac.h_e


@dataclass(frozen=True)
class GlobalSpatialForms:
    """Operators for the *global* spatial indicator on a (quasi-)uniform mesh, where ``h_K`` is
    constant so eta_S^2 collapses to global bilinear/linear/constant forms in u (``docs/math.md``):

        eta_S^2 = h^2 ( int f^2 - 2 F.w + w^T M w ) + u_n^T G_jump u_n,   w = (u_n - u_prev)/Dt.

    ``M`` (global mass), ``G_jump = sum_e h_e^2 l_e l_e^T`` (global edge-jump, sparse), ``F`` (global
    load), and the data constants are returned; the u-dependent pieces are then evaluated either
    classically (exact) or quantumly (Hadamard tests) -- *the same algebra*.
    """

    h2: float
    int_f2: float
    M: sp.csr_matrix
    F: FloatArray
    G_jump: sp.csr_matrix


def global_spatial_forms(
    space: FunctionSpace, problem: GaussianHotspot, t_n: float, kappa: float
) -> GlobalSpatialForms:
    from qafem.fem.assembly import assemble_load, assemble_mass

    b = space.basis
    x = np.asarray(b.global_coordinates())
    f_qp = problem.source(x[0], x[1], t_n)
    int_f2 = float(np.sum(f_qp**2 * b.dx))
    F = assemble_load(space, lambda xx, yy: problem.source(xx, yy, t_n))
    M = assemble_mass(space)
    J, h_e = jump_matrix(space, kappa)
    G_jump = (J.T @ (J.multiply((h_e**2)[:, None]))).tocsr()  # sum_e h_e^2 l_e l_e^T
    h = float(element_diameters(space.mesh).max())  # constant on a uniform mesh
    return GlobalSpatialForms(h2=h**2, int_f2=int_f2, M=M, F=F, G_jump=G_jump)


def assemble_global_spatial_sq(
    forms: GlobalSpatialForms, u_n: FloatArray, u_prev: FloatArray, dt: float,
    quadratic, cross, linear,  # type: ignore[no-untyped-def]
) -> float:
    """Recombine eta_S^2 from the global forms via a pluggable evaluator (classical or quantum).

    ``quadratic(u, B)`` = u^T B u, ``cross(u_prev, u, B)`` = u_prev^T B u, ``linear(F, u)`` = F.u.
    Using the (u_n, u_prev) cross expansion honours the parabolic carry-over.
    """
    M, G = forms.M, forms.G_jump
    # w^T M w = (1/Dt^2)[ u_n^T M u_n - 2 u_prev^T M u_n + u_prev^T M u_prev ]
    wMw = (quadratic(u_n, M) - 2.0 * cross(u_prev, u_n, M) + quadratic(u_prev, M)) / dt**2
    Fw = (linear(forms.F, u_n) - linear(forms.F, u_prev)) / dt
    edge = quadratic(u_n, G)
    return forms.h2 * (forms.int_f2 - 2.0 * Fw + wMw) + edge


def data_oscillation_sq(
    space: FunctionSpace, problem: GaussianHotspot, t_n: float
) -> FloatArray:
    """``osc_K^2 = h_K^2 || f - mean_K f ||_{L2(K)}^2`` per element."""
    b = space.basis
    x = np.asarray(b.global_coordinates())
    f_qp = problem.source(x[0], x[1], t_n)
    areaK = np.sum(b.dx, axis=1)
    int_f = np.sum(f_qp * b.dx, axis=1)
    int_f2 = np.sum(f_qp**2 * b.dx, axis=1)
    var = int_f2 - int_f**2 / areaK  # || f - mean ||^2_{L2(K)}
    return element_diameters(space.mesh) ** 2 * np.maximum(var, 0.0)
