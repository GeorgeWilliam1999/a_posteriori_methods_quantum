"""Amplitude encoding and (Hermitian) block-encoding.

For a small prototype we build block-encodings *explicitly* via the one-ancilla Hermitian dilation

    U = [[ H_hat,  S ],
         [  S,   -H_hat ]],     H_hat = H/alpha,  S = sqrt(I - H_hat^2),

which is real, symmetric and orthogonal (hence unitary), with top-left block exactly ``H/alpha``.
This is transparent and exactly verifiable. FABLE (Camps & Van Beeumen) is the scalable *gate-level*
route to the same object for large, sparse H; the algebra downstream is identical, only the circuit
synthesis differs. We flag where a real implementation would swap this dilation for a FABLE circuit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def num_state_qubits(dim: int) -> int:
    """Number of qubits needed to amplitude-encode a vector of length ``dim``."""
    if dim < 1:
        raise ValueError("dim must be >= 1")
    return max(1, int(np.ceil(np.log2(dim))))


def _pad_pow2_vector(v: NDArray[np.floating]) -> NDArray[np.floating]:
    n = num_state_qubits(len(v))
    out = np.zeros(2**n, dtype=float)
    out[: len(v)] = v
    return out


def _pad_pow2_matrix(B: NDArray[np.floating]) -> NDArray[np.floating]:
    d = B.shape[0]
    n = num_state_qubits(d)
    out = np.zeros((2**n, 2**n), dtype=float)
    out[:d, :d] = B
    return out


def amplitude_encode(u: NDArray[np.floating]) -> tuple[NDArray[np.floating], float]:
    """Return the normalised, power-of-two-padded statevector ``psi`` and the norm ``||u||``.

    ``u = ||u|| * psi[:len(u)]`` exactly (padding amplitudes are zero), so multiplying a normalised
    expectation by ``||u||^2`` recovers the unnormalised bilinear form.
    """
    norm = float(np.linalg.norm(u))
    if norm == 0.0:
        raise ValueError("cannot amplitude-encode the zero vector")
    return _pad_pow2_vector(u) / norm, norm


@dataclass(frozen=True)
class HermitianBlockEncoding:
    """An (alpha, 1, 0) block-encoding of a real symmetric matrix ``H`` (one ancilla qubit).

    Attributes
    ----------
    H_padded:
        ``H`` padded to size ``2**n_state_qubits``.
    alpha:
        Sub-normalisation; ``alpha >= ||H||_2`` so that ``||H/alpha||_2 <= 1``.
    unitary:
        The ``2**(n_state_qubits+1)`` dilation unitary ``U``.
    """

    H_padded: NDArray[np.floating]
    alpha: float
    unitary: NDArray[np.floating]
    n_state_qubits: int
    n_ancilla: int = 1

    @classmethod
    def from_matrix(
        cls, H: NDArray[np.floating], alpha: float | None = None, atol: float = 1e-10
    ) -> "HermitianBlockEncoding":
        H = np.asarray(H, dtype=float)
        if H.ndim != 2 or H.shape[0] != H.shape[1]:
            raise ValueError("H must be square")
        if np.abs(H - H.T).max() > atol:
            raise ValueError("H must be symmetric for a Hermitian block-encoding")

        Hp = _pad_pow2_matrix(H)
        n = num_state_qubits(H.shape[0])
        # eigendecomposition gives an exact real symmetric sqrt(I - H_hat^2)
        evals, V = np.linalg.eigh(Hp)
        spec = float(np.abs(evals).max())
        a = spec * (1.0 + 1e-12) if alpha is None else float(alpha)
        if a < spec - 1e-12:
            raise ValueError(f"alpha={a} below spectral norm {spec}; ||H/alpha|| would exceed 1")
        a = max(a, 1e-300)
        lam = evals / a
        s = np.sqrt(np.clip(1.0 - lam**2, 0.0, 1.0))
        H_hat = (V * lam) @ V.T
        S = (V * s) @ V.T
        U = np.block([[H_hat, S], [S, -H_hat]])
        return cls(H_padded=Hp, alpha=a, unitary=U, n_state_qubits=n)

    @property
    def H_hat(self) -> NDArray[np.floating]:
        """The sub-normalised matrix ``H/alpha`` (= the top-left block of ``unitary``)."""
        d = 2**self.n_state_qubits
        return self.unitary[:d, :d]

    def top_left_block_error(self) -> float:
        """``|| top-left block - H_padded/alpha ||_max`` -- should be ~machine precision."""
        return float(np.abs(self.H_hat - self.H_padded / self.alpha).max())

    def gate(self):  # type: ignore[no-untyped-def]
        """Return the dilation as a qiskit ``UnitaryGate`` (ancilla = most-significant qubit)."""
        from qiskit.circuit.library import UnitaryGate

        return UnitaryGate(self.unitary, label="U_B")
