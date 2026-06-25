"""FEM operator sanity, and the key cross-check that the explicit local element matrices
reproduce scikit-fem's global assembly (this is what backs the Phase-4 'explicit local matrices'
design choice -- see docs/PLAN.md §0)."""

from __future__ import annotations

import numpy as np

from qafem.fem.assembly import (
    assemble_mass,
    assemble_stiffness,
    local_element_matrices,
)
from qafem.fem.mesh import unit_square_mesh
from qafem.fem.spaces import FunctionSpace


def _space(nref: int = 3) -> FunctionSpace:
    return FunctionSpace.p1(unit_square_mesh(nref), intorder=4)


def test_mass_symmetric_and_total_area() -> None:
    M = assemble_mass(_space())
    assert abs(M - M.T).max() < 1e-14
    # ∫_Ω 1 dx = 1^T M 1 = area of the unit square
    assert np.isclose(M.sum(), 1.0)


def test_mass_is_positive_definite() -> None:
    M = assemble_mass(_space())
    rng = np.random.default_rng(0)
    for _ in range(20):
        v = rng.standard_normal(M.shape[0])
        assert v @ (M @ v) > 0.0


def test_stiffness_symmetric_and_annihilates_constants() -> None:
    K = assemble_stiffness(_space(), kappa=1.0)
    assert abs(K - K.T).max() < 1e-14
    # ∇(const) = 0  =>  K @ 1 = 0
    ones = np.ones(K.shape[0])
    assert np.allclose(K @ ones, 0.0, atol=1e-12)


def test_stiffness_scales_with_kappa() -> None:
    s = _space()
    assert np.allclose(
        assemble_stiffness(s, kappa=2.5).toarray(),
        2.5 * assemble_stiffness(s, kappa=1.0).toarray(),
    )


def test_local_matrices_reproduce_global() -> None:
    s = _space()
    kappa = 1.7
    M = assemble_mass(s)
    K = assemble_stiffness(s, kappa=kappa)
    loc = local_element_matrices(s, kappa=kappa)

    Mg = loc.scatter(loc.mass, s.n_dofs)
    Kg = loc.scatter(loc.stiffness, s.n_dofs)
    assert abs(Mg - M).max() < 1e-12
    assert abs(Kg - K).max() < 1e-12
    # element areas tile the unit square
    assert np.isclose(loc.areas.sum(), 1.0)
