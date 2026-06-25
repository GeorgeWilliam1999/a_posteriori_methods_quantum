"""Quantum layer (Phases 4-5): block-encoded a posteriori estimation + emulated QLSA solve.

The research payload mirrors arXiv:2504.01646 §III: the FEM solution is held as an amplitude-encoded
state |u> = u/||u||, and the bilinear forms that make up the error indicators (u^T B u, with
B in {M, K, M_K, ...}) are evaluated as block-encoded expectation values via Hadamard tests,

    u^T B u = ||u||^2 * alpha * Re<psi| U_B |psi>     (U_B an (alpha,1)-block-encoding of B).

This subpackage keeps the *same* algebra definitions as the classical estimator
(:mod:`qafem.estimators.forms`) so the two are swappable -- the Phase-4 correctness check is simply
"does the noiseless quantum evaluation reproduce the classical one exactly?".

Requires qiskit (optional extra); importing this module is what pulls it in, so the classical
baseline never needs qiskit.
"""

from __future__ import annotations

from qafem.quantum.encoding import (
    HermitianBlockEncoding,
    amplitude_encode,
    num_state_qubits,
)
from qafem.quantum.estimation import (
    quantum_cross,
    quantum_linear,
    quantum_quadratic,
    sampled_quadratic,
)
from qafem.quantum.solver import EmulatedQLSASolver

__all__ = [
    "EmulatedQLSASolver",
    "HermitianBlockEncoding",
    "amplitude_encode",
    "num_state_qubits",
    "quantum_cross",
    "quantum_linear",
    "quantum_quadratic",
    "sampled_quadratic",
]
