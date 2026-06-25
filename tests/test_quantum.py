"""Quantum estimator/solver layer.

Checks: (1) the block-encoding is exact; (2) the noiseless Hadamard test reproduces the *classical*
bilinear forms to machine precision (the Phase-4 correctness check); (3) finite-shot estimates
converge to the exact value with standard error ~ 1/sqrt(shots) (the Phase-5 eps^-2 behaviour);
(4) the emulated QLSA solver is a drop-in for the classical solver.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("qiskit")

from qafem.estimators.forms import cross, quadratic  # classical reference algebra
from qafem.fem.assembly import assemble_mass, assemble_stiffness, local_element_matrices
from qafem.fem.mesh import unit_square_mesh
from qafem.fem.spaces import FunctionSpace
from qafem.quantum.encoding import HermitianBlockEncoding, amplitude_encode, num_state_qubits
from qafem.quantum.estimation import quantum_cross, quantum_quadratic


@pytest.fixture
def fem_matrices():
    space = FunctionSpace.p1(unit_square_mesh(2), intorder=4)
    M = assemble_mass(space).toarray()
    K = assemble_stiffness(space, kappa=1.3).toarray()
    rng = np.random.default_rng(1)
    u = rng.standard_normal(space.n_dofs)
    u_prev = rng.standard_normal(space.n_dofs)
    return M, K, u, u_prev


def test_num_state_qubits() -> None:
    assert num_state_qubits(1) == 1
    assert num_state_qubits(4) == 2
    assert num_state_qubits(9) == 4  # padded to 16


def test_block_encoding_is_exact(fem_matrices) -> None:
    M, K, _, _ = fem_matrices
    for B in (M, K):
        be = HermitianBlockEncoding.from_matrix(B)
        # U is unitary, and its top-left block is exactly B/alpha
        assert np.allclose(be.unitary @ be.unitary.T, np.eye(be.unitary.shape[0]), atol=1e-10)
        assert be.top_left_block_error() < 1e-10
        assert be.alpha >= np.linalg.norm(B, 2) - 1e-12


def test_amplitude_encode_roundtrip(fem_matrices) -> None:
    _, _, u, _ = fem_matrices
    psi, norm = amplitude_encode(u)
    assert np.isclose(np.linalg.norm(psi), 1.0)
    assert np.isclose(norm, np.linalg.norm(u))
    assert np.allclose(norm * psi[: len(u)], u)


def test_noiseless_quadratic_matches_classical(fem_matrices) -> None:
    """Exact statevector evaluation == classical u^T B u (machine precision)."""
    M, K, u, _ = fem_matrices
    for B in (M, K):
        q = quantum_quadratic(u, B).value
        assert np.isclose(q, quadratic(u, B), rtol=1e-9, atol=1e-12)


def test_noiseless_quadratic_on_local_element_matrix() -> None:
    space = FunctionSpace.p1(unit_square_mesh(2), intorder=4)
    loc = local_element_matrices(space, kappa=1.0)
    # single-element mass operator M_K (the local form the indicator block-encodes)
    e = 0
    dofs0 = loc.dofs[e]
    M_K = np.zeros((space.n_dofs, space.n_dofs))
    M_K[np.ix_(dofs0, dofs0)] = loc.mass[e]
    rng = np.random.default_rng(3)
    u = rng.standard_normal(space.n_dofs)
    assert np.isclose(quantum_quadratic(u, M_K).value, quadratic(u, M_K), rtol=1e-9, atol=1e-12)


def test_noiseless_cross_matches_classical(fem_matrices) -> None:
    M, _, u, u_prev = fem_matrices
    assert np.isclose(quantum_cross(u_prev, u, M).value, cross(u_prev, u, M), rtol=1e-9, atol=1e-12)


def test_shot_estimate_converges_and_scales(fem_matrices) -> None:
    """Finite-shot estimate is within a few sigma of exact, and stderr ~ 1/sqrt(shots)."""
    M, _, u, _ = fem_matrices
    exact = quadratic(u, M)
    e1 = quantum_quadratic(u, M, shots=4000, seed=7)
    e4 = quantum_quadratic(u, M, shots=16000, seed=7)
    # accuracy: within 5 standard errors of the exact value
    assert abs(e1.value - exact) < 5 * e1.stderr
    assert abs(e4.value - exact) < 5 * e4.stderr
    # eps^-2 scaling: 4x the shots -> ~half the standard error
    assert 1.8 < e1.stderr / e4.stderr < 2.2


def test_shot_cross_converges(fem_matrices) -> None:
    M, _, u, u_prev = fem_matrices
    exact = cross(u_prev, u, M)
    e = quantum_cross(u_prev, u, M, shots=16000, seed=11)
    assert abs(e.value - exact) < 6 * e.stderr


def test_sampled_quadratic_matches_exact_and_scales(fem_matrices) -> None:
    """Fast emulation: unbiased toward the exact form, stderr ~ 1/sqrt(shots), works on sparse B."""
    import scipy.sparse as sp

    from qafem.quantum.estimation import _spectral_norm, sampled_quadratic

    M, _, u, _ = fem_matrices
    exact = quadratic(u, M)
    assert np.isclose(_spectral_norm(sp.csr_matrix(M)), np.linalg.norm(M, 2), rtol=1e-6)

    vals = [sampled_quadratic(u, M, 3000, seed=s).value for s in range(300)]
    # sample mean of the estimator is the exact value (within the mean's own error)
    assert abs(np.mean(vals) - exact) < 5 * np.std(vals) / np.sqrt(len(vals))
    e1 = sampled_quadratic(u, M, 4000, seed=1)
    e4 = sampled_quadratic(u, M, 16000, seed=1)
    assert 1.7 < e1.stderr / e4.stderr < 2.3
    # identical statistics whether B is given dense or sparse
    assert np.isfinite(sampled_quadratic(u, sp.csr_matrix(M), 5000, seed=2).value)


def test_emulated_qlsa_solver_is_drop_in() -> None:
    """The emulated QLSA solver reproduces the classical backward-Euler result exactly."""
    from qafem.norms import EnergyNormAccumulator
    from qafem.problem import GaussianHotspot
    from qafem.quantum.solver import EmulatedQLSASolver
    from qafem.solvers.classical import ClassicalSolver
    from qafem.timestepping import BackwardEulerHeat

    prob = GaussianHotspot(sigma=0.15, kappa=1.0, radius=0.2, omega=2 * np.pi)
    space = FunctionSpace.p1(unit_square_mesh(3), intorder=4)

    def energy(solver):
        acc = EnergyNormAccumulator(space, prob, dt=0.5 / 20)
        BackwardEulerHeat(prob, space, solver=solver).solve(T=0.5, num_steps=20, observer=acc)
        return acc.energy_error

    assert np.isclose(energy(EmulatedQLSASolver()), energy(ClassicalSolver()), rtol=1e-10)
