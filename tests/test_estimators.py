"""Phase-2 residual a posteriori estimators.

Verifies: the indicator is genuinely computed from u_h + data; the form expansion equals the direct
quadrature/jump computation; the *quantum* (block-encoded) noiseless evaluation reproduces the real
indicator exactly; and the estimator is reliable+efficient (effectivity index bounded & stable).
"""

from __future__ import annotations

import numpy as np
import pytest

from qafem.estimators.forms import cross, linear, quadratic
from qafem.estimators.spatial import (
    assemble_global_spatial_sq,
    data_oscillation_sq,
    element_gradients,
    global_spatial_forms,
    interior_facets,
    jump_matrix,
    spatial_indicator_sq,
)
from qafem.estimators.study import effectivity_study
from qafem.estimators.temporal import temporal_indicator_sq
from qafem.fem.assembly import assemble_stiffness
from qafem.fem.mesh import unit_square_mesh
from qafem.fem.spaces import FunctionSpace
from qafem.problem import GaussianHotspot
from qafem.solvers.classical import ClassicalSolver
from qafem.timestepping import BackwardEulerHeat


def _solved(nref: int, nsteps: int = 20, T: float = 0.4):
    prob = GaussianHotspot(sigma=0.15, kappa=1.0, radius=0.2, omega=2 * np.pi)
    space = FunctionSpace.p1(unit_square_mesh(nref), intorder=4)
    snaps: dict[int, tuple[float, np.ndarray]] = {}
    BackwardEulerHeat(prob, space, solver=ClassicalSolver()).solve(
        T=T, num_steps=nsteps, observer=lambda n, t, u: snaps.__setitem__(n, (t, u.copy())))
    t_n, u_n = snaps[nsteps]
    _, u_prev = snaps[nsteps - 1]
    return prob, space, u_n, u_prev, t_n, T / nsteps


def test_spatial_indicator_nonnegative_and_per_element() -> None:
    prob, space, u_n, u_prev, t_n, dt = _solved(3)
    eta = spatial_indicator_sq(space, prob, u_n, u_prev, t_n, dt, kappa=1.0)
    assert eta.shape == (space.mesh.t.shape[1],)
    assert np.all(eta >= 0.0)


def test_jump_matrix_matches_direct_jump() -> None:
    prob, space, u_n, u_prev, t_n, dt = _solved(3)
    J, _ = jump_matrix(space, kappa=1.0)
    fac = interior_facets(space)
    g = element_gradients(space, u_n)
    direct = 1.0 * np.einsum("ed,de->e", g[fac.kp] - g[fac.km], fac.normal)
    assert np.allclose(J @ u_n, direct, atol=1e-12)


def test_global_forms_equal_per_element_sum() -> None:
    """On a uniform mesh, eta_S^2 via global bilinear forms == sum of direct per-element eta_{S,K}^2."""
    prob, space, u_n, u_prev, t_n, dt = _solved(4)
    direct = float(spatial_indicator_sq(space, prob, u_n, u_prev, t_n, dt, 1.0).sum())
    forms = global_spatial_forms(space, prob, t_n, kappa=1.0)
    via = assemble_global_spatial_sq(forms, u_n, u_prev, dt, quadratic, cross, linear)
    assert np.isclose(direct, via, rtol=1e-10)


def test_temporal_indicator() -> None:
    prob, space, u_n, u_prev, t_n, dt = _solved(3)
    K = assemble_stiffness(space, kappa=1.0)
    d = u_n - u_prev
    assert np.isclose(temporal_indicator_sq(u_n, u_prev, dt, K), dt * float(d @ (K @ d)))
    assert temporal_indicator_sq(u_n, u_n, dt, K) == 0.0  # no time change -> no temporal error


def test_data_oscillation_nonnegative() -> None:
    prob, space, u_n, u_prev, t_n, dt = _solved(3)
    assert np.all(data_oscillation_sq(space, prob, t_n) >= 0.0)


def test_quantum_noiseless_reproduces_real_indicator() -> None:
    """The block-encoded Hadamard-test evaluation of the *actual* eta_S^2 == classical (Phase-4 check)."""
    pytest.importorskip("qiskit")
    from qafem.quantum.estimation import quantum_cross, quantum_linear, quantum_quadratic

    prob, space, u_n, u_prev, t_n, dt = _solved(3)
    forms = global_spatial_forms(space, prob, t_n, kappa=1.0)
    classical = float(spatial_indicator_sq(space, prob, u_n, u_prev, t_n, dt, 1.0).sum())
    quantum = assemble_global_spatial_sq(
        forms, u_n, u_prev, dt,
        lambda u, B: quantum_quadratic(u, B.toarray()).value,
        lambda up, u, B: quantum_cross(up, u, B.toarray()).value,
        lambda F, u: quantum_linear(F, u).value,
    )
    assert np.isclose(quantum, classical, rtol=1e-9, atol=1e-10)


@pytest.mark.slow
def test_effectivity_bounded_and_stable() -> None:
    prob = GaussianHotspot(sigma=0.15, kappa=1.0, radius=0.2, omega=2 * np.pi)
    pts = effectivity_study(prob, T=0.5, refinements=[2, 3, 4, 5], n_steps=40)
    idx = np.array([p.effectivity for p in pts])
    assert np.all(idx > 1.0) and np.all(idx < 20.0)          # reliable & efficient (bounded band)
    assert idx.std() / idx.mean() < 0.05                     # stable under refinement
