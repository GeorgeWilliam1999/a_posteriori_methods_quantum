"""Hadamard-test estimation of the indicator bilinear forms.

Mirrors :mod:`qafem.estimators.forms` (the classical ``u^T B u`` / cross / linear) but evaluates the
forms on amplitude-encoded states via a block-encoding ``U_B`` and a Hadamard test:

    u^T B u        = ||u||^2 * alpha * Re<0_a, psi| U_B |0_a, psi>       (same-state)
    u_prev^T B u   = ||u_prev|| ||u|| * alpha * Re<0_a, psi1| U_B |0_a, psi2>   (cross-state)

The Hadamard-test ancilla outcome is Bernoulli, so a finite-shot estimate has standard error
``∝ 1/sqrt(shots)`` -- i.e. the cost to reach additive accuracy ``eps`` scales like ``eps^-2``
(Phase 5). With ``shots=None`` the exact (statevector) value is returned, which equals the classical
form to machine precision (the Phase-4 correctness check).

`[Δ-PARABOLIC]` ``quantum_cross`` realises the previous-step coupling ``u_prev^T B u`` -- the quantum
carry-over term Maxwell does not have (see ``docs/PLAN.md`` §2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from qafem.quantum.encoding import HermitianBlockEncoding, amplitude_encode


@dataclass(frozen=True)
class Estimate:
    """An estimated form value with its (1-sigma) standard error.

    ``stderr == 0`` and ``shots is None`` for the exact statevector evaluation.
    """

    value: float
    stderr: float
    shots: int | None

    def __float__(self) -> float:
        return self.value


def _prep_unitary(psi: NDArray[np.floating]) -> NDArray[np.floating]:
    """A real unitary ``V`` with ``V[:, 0] == psi`` (so ``V|0> = |psi>``)."""
    dim = len(psi)
    M = np.eye(dim)
    M[:, 0] = psi
    Q, R = np.linalg.qr(M)
    # fix the global sign so column 0 matches psi (QR may flip)
    Q = Q * np.sign(np.where(np.diag(R) == 0, 1.0, np.diag(R)))
    if np.dot(Q[:, 0], psi) < 0:
        Q[:, 0] *= -1
    return Q


def quantum_quadratic(
    u: NDArray[np.floating],
    B: NDArray[np.floating],
    *,
    shots: int | None = None,
    seed: int | None = None,
) -> Estimate:
    """Estimate ``u^T B u`` (B real symmetric) via a block-encoded Hadamard test."""
    be = HermitianBlockEncoding.from_matrix(B)
    psi, norm = amplitude_encode(u)
    d = 2**be.n_state_qubits
    phi = np.concatenate([psi, np.zeros(d)])  # |0>_ancilla ⊗ |psi>

    if shots is None:
        z = float(phi @ (be.unitary @ phi))  # Re<phi|U|phi> = <psi|H_hat|psi>
        return Estimate(value=norm**2 * be.alpha * z, stderr=0.0, shots=None)

    z_hat, se_z = _hadamard_test_shots(be, psi, seed=seed, shots=shots)
    scale = norm**2 * be.alpha
    return Estimate(value=scale * z_hat, stderr=scale * se_z, shots=shots)


def quantum_cross(
    u_prev: NDArray[np.floating],
    u: NDArray[np.floating],
    B: NDArray[np.floating],
    *,
    shots: int | None = None,
    seed: int | None = None,
) -> Estimate:
    """Estimate ``u_prev^T B u`` (the parabolic cross/carry-over form)."""
    be = HermitianBlockEncoding.from_matrix(B)
    psi1, n1 = amplitude_encode(u_prev)
    psi2, n2 = amplitude_encode(u)
    d = 2**be.n_state_qubits
    phi1 = np.concatenate([psi1, np.zeros(d)])
    phi2 = np.concatenate([psi2, np.zeros(d)])

    if shots is None:
        z = float(phi1 @ (be.unitary @ phi2))
        return Estimate(value=n1 * n2 * be.alpha * z, stderr=0.0, shots=None)

    z_hat, se_z = _cross_hadamard_test_shots(be, psi1, psi2, seed=seed, shots=shots)
    scale = n1 * n2 * be.alpha
    return Estimate(value=scale * z_hat, stderr=scale * se_z, shots=shots)


# --- fast sampling emulation (for scaling studies on large systems) -------------------
def _spectral_norm(B) -> float:  # type: ignore[no-untyped-def]
    """||B||_2 for dense or sparse symmetric B (cheap; avoids building the block-encoding)."""
    if sp.issparse(B):
        if B.shape[0] <= 2:
            return float(np.abs(np.linalg.eigvalsh(B.toarray())).max())
        vals = spla.eigsh(B.asfptype(), k=1, which="LM", return_eigenvectors=False)
        return float(abs(vals[0]))
    return float(np.abs(np.linalg.eigvalsh(np.asarray(B, dtype=float))).max())


def sampled_quadratic(
    u: NDArray[np.floating],
    B,  # type: ignore[no-untyped-def]
    shots: int,
    *,
    alpha: float | None = None,
    seed: int | None = None,
) -> Estimate:
    """Fast emulation of the Hadamard-test estimate of ``u^T B u``.

    Draws from the *exact* Bernoulli distribution the circuit would produce -- the control qubit
    measures ``0`` with probability ``(1 + z)/2``, ``z = u^T B u / (alpha ||u||^2)`` -- so the result
    is statistically identical to :func:`quantum_quadratic` with ``shots`` set, but without
    synthesising a dense block-encoding (infeasible past a handful of qubits).  Use for shot-noise /
    convergence studies on full-size FEM systems; use :func:`quantum_quadratic` for the small-scale
    real-circuit check.  ``B`` may be sparse.
    """
    val = float(u @ (B @ u))
    nrm2 = float(u @ u)
    a = _spectral_norm(B) if alpha is None else float(alpha)
    z = val / (a * nrm2)
    n0 = int(np.random.default_rng(seed).binomial(shots, 0.5 * (1.0 + z)))
    z_hat = (2 * n0 - shots) / shots
    scale = nrm2 * a
    return Estimate(value=scale * z_hat, stderr=scale * np.sqrt(max(0.0, 1 - z_hat**2) / shots),
                    shots=shots)


def quantum_linear(
    F: NDArray[np.floating], u: NDArray[np.floating], *,
    shots: int | None = None, seed: int | None = None,
) -> Estimate:
    """Estimate the linear form ``F . u`` as an overlap ``||F|| ||u|| <psi_F|psi_u>``.

    Noiseless: exact.  With ``shots``: the overlap (swap/Hadamard) test reads the control ``0`` with
    probability ``(1 + z)/2``, ``z = F.u / (||F|| ||u||)``; we draw from that exact distribution
    (statistically identical to the circuit, no synthesis).  Used for the load-vector term
    ``F_K . w`` of the residual indicator.
    """
    nF = float(np.linalg.norm(F))
    nu = float(np.linalg.norm(u))
    val = float(F @ u)
    if nF == 0.0 or nu == 0.0:
        return Estimate(value=0.0, stderr=0.0, shots=shots)
    if shots is None:
        return Estimate(value=val, stderr=0.0, shots=None)
    z = val / (nF * nu)
    n0 = int(np.random.default_rng(seed).binomial(shots, 0.5 * (1.0 + z)))
    z_hat = (2 * n0 - shots) / shots
    scale = nF * nu
    return Estimate(value=scale * z_hat, stderr=scale * np.sqrt(max(0.0, 1 - z_hat**2) / shots),
                    shots=shots)


# --- shot-based Hadamard-test circuits (real qiskit; small systems) -------------------
def _counts_to_z(counts: dict[str, int], shots: int) -> tuple[float, float]:
    n0 = counts.get("0", 0)
    n1 = counts.get("1", 0)
    z = (n0 - n1) / shots
    se = float(np.sqrt(max(0.0, 1.0 - z**2) / shots))  # var(Z_hat) = (1 - z^2)/shots
    return z, se


def _hadamard_test_shots(
    be: HermitianBlockEncoding, psi: NDArray[np.floating], *, shots: int, seed: int | None
) -> tuple[float, float]:
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.library import StatePreparation
    from qiskit.primitives import StatevectorSampler

    n = be.n_state_qubits
    cr = ClassicalRegister(1, "meas")
    qc = QuantumCircuit(QuantumRegister(n + 2, "q"), cr)  # [0..n-1]=state, [n]=BE anc, [n+1]=ctrl
    qc.append(StatePreparation(psi), range(n))
    qc.h(n + 1)
    qc.append(be.gate().control(1), [n + 1, *range(n), n])  # ctrl, then U on [state..., ancilla]
    qc.h(n + 1)
    qc.measure(n + 1, 0)

    res = StatevectorSampler(seed=seed).run([qc], shots=shots).result()
    return _counts_to_z(res[0].data.meas.get_counts(), shots)


def _cross_hadamard_test_shots(
    be: HermitianBlockEncoding,
    psi1: NDArray[np.floating],
    psi2: NDArray[np.floating],
    *,
    shots: int,
    seed: int | None,
) -> tuple[float, float]:
    """Hadamard test for Re<0,psi1|U|0,psi2> using controlled state preparations.

    Build (|0>|psi2> + |1>|psi1>)/sqrt2 with controlled-V2 / controlled-V1, apply controlled-U on the
    |0> branch, then read <X> on the control = Re<0,psi1|U|0,psi2>.
    """
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.library import UnitaryGate
    from qiskit.primitives import StatevectorSampler

    n = be.n_state_qubits
    V1 = UnitaryGate(_prep_unitary(psi1), label="V1")
    V2 = UnitaryGate(_prep_unitary(psi2), label="V2")
    cr = ClassicalRegister(1, "meas")
    qc = QuantumCircuit(QuantumRegister(n + 2, "q"), cr)  # [0..n-1]=state, [n]=BE anc, [n+1]=ctrl
    ctrl = n + 1
    qc.h(ctrl)
    qc.append(V2.control(1, ctrl_state=0), [ctrl, *range(n)])  # control=0 -> prepare psi2
    qc.append(V1.control(1, ctrl_state=1), [ctrl, *range(n)])  # control=1 -> prepare psi1
    qc.append(be.gate().control(1, ctrl_state=0), [ctrl, *range(n), n])  # U on the |0> branch
    qc.h(ctrl)
    qc.measure(ctrl, 0)

    res = StatevectorSampler(seed=seed).run([qc], shots=shots).result()
    return _counts_to_z(res[0].data.meas.get_counts(), shots)
