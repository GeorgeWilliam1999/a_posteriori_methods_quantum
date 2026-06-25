#!/usr/bin/env python
"""Benchmark the maximum system size (qubit count) the quantum layer can evaluate, per method.

The quantum a posteriori estimator can be evaluated three ways, with very different ceilings:

* ``sampled``  -- fast emulation of the Hadamard-test *sampling* (draws from the exact Bernoulli
  distribution the circuit would produce; needs only a sparse mat-vec and ``||B||_2``).  Scales to
  whatever the classical FEM solve handles.
* ``blockenc`` -- the exact noiseless value obtained by *materialising the dense block-encoding
  unitary* (eigendecomposition of the padded operator + a dense 2^(n+1) unitary).  Limited by the
  eigendecomposition time / dense-matrix memory.
* ``circuit``  -- a genuine qiskit Hadamard-test circuit, statevector-simulated.  Limited hardest, by
  the synthesis of the dense block-encoding ``UnitaryGate`` into ~4^k basis gates.

The state register holds ``n = ceil(log2 N)`` qubits for ``N`` DoFs; the Hadamard test adds a
block-encoding ancilla and a control qubit (``n + 2`` total).  Each trial runs in its own process with
a wall-clock timeout so a hang or OOM cannot stall the sweep.

Usage:  python scripts/quantum_scaling.py [--timeout 200]
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def _trial(method: str, nref: int, shots: int, q: "mp.Queue") -> None:
    try:
        import time

        from qafem.fem.assembly import assemble_stiffness
        from qafem.fem.mesh import unit_square_mesh
        from qafem.fem.spaces import FunctionSpace
        from qafem.problem import GaussianHotspot
        from qafem.quantum.encoding import num_state_qubits
        from qafem.solvers.classical import ClassicalSolver
        from qafem.timestepping import BackwardEulerHeat

        prob = GaussianHotspot(sigma=0.15, kappa=1.0, radius=0.2, omega=2 * np.pi)
        space = FunctionSpace.p1(unit_square_mesh(nref), intorder=3)
        snaps: dict[int, np.ndarray] = {}
        BackwardEulerHeat(prob, space, solver=ClassicalSolver()).solve(
            T=0.2, num_steps=4, observer=lambda n, t, u: snaps.__setitem__(n, u.copy())
        )
        u = snaps[4]
        Ks = assemble_stiffness(space, kappa=1.0)

        t0 = time.time()
        if method == "sampled":
            from qafem.quantum.estimation import sampled_quadratic

            sampled_quadratic(u, Ks, shots, seed=0)
        elif method == "blockenc":
            from qafem.quantum.estimation import quantum_quadratic

            quantum_quadratic(u, Ks.toarray())
        elif method == "circuit":
            from qafem.quantum.estimation import quantum_quadratic

            quantum_quadratic(u, Ks.toarray(), shots=shots, seed=0)
        else:
            raise ValueError(method)
        q.put(("OK", space.n_dofs, num_state_qubits(space.n_dofs), time.time() - t0))
    except Exception as exc:  # noqa: BLE001 - report any failure as a trial result
        q.put(("ERR", repr(exc)[:80], 0, 0.0))


def run_trial(method: str, nref: int, timeout: float, shots: int) -> tuple[str, int, int, float]:
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    p = ctx.Process(target=_trial, args=(method, nref, shots, q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join()
        return ("TIMEOUT", 0, 0, timeout)
    return q.get() if not q.empty() else ("KILLED(OOM?)", 0, 0, 0.0)


# nref ranges chosen per method's expected ceiling (state qubits = ceil(log2 N))
PLAN = {
    "circuit": [2, 3, 4],
    "blockenc": [2, 3, 4, 5, 6, 7],
    "sampled": [2, 4, 6, 7, 8, 9, 10],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=200.0, help="per-trial wall-clock limit (s)")
    ap.add_argument("--shots", type=int, default=4000)
    args = ap.parse_args()

    print(f"{'method':>9} {'nref':>5} {'N':>7} {'state_q':>8} {'total_q':>8} {'status':>14} {'time_s':>8}")
    rows: list[tuple[str, int, int, str, float]] = []
    max_q: dict[str, int] = {}
    for method, nrefs in PLAN.items():
        for nref in nrefs:
            status, N, nq, t = run_trial(method, nref, args.timeout, args.shots)
            ok = status == "OK"
            tq = (nq + 2) if ok else 0
            print(f"{method:>9} {nref:>5} {N if ok else '-':>7} {nq if ok else '-':>8} "
                  f"{tq if ok else '-':>8} {status:>14} {t:>8.2f}")
            if ok:
                rows.append((method, N, tq, status, t))
                max_q[method] = max(max_q.get(method, 0), tq)
            else:
                break  # first failure marks the ceiling for this method

    print("\nMaximum feasible TOTAL qubits per method (within "
          f"{args.timeout:.0f}s/trial):")
    for m in PLAN:
        print(f"  {m:>9}: {max_q.get(m, 0)} qubits")

    _plot(rows)


def _plot(rows: list[tuple[str, int, int, str, float]]) -> None:
    if not rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for method, style in [("sampled", "C2o-"), ("blockenc", "C0s-"), ("circuit", "C3^-")]:
        pts = [(tq, t) for (m, N, tq, s, t) in rows if m == method]
        if pts:
            tq, t = zip(*sorted(pts))
            ax.semilogy(tq, t, style, label=method)
    ax.set(xlabel="total qubits (= ceil(log2 N) + 2)", ylabel="wall-clock time per evaluation (s)",
           title="Quantum estimator: cost vs system size")
    ax.grid(True, which="both", ls=":")
    ax.legend()
    fig.tight_layout()
    out = REPO / "outputs" / "quantum_scaling.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"\nfigure -> {out}")


if __name__ == "__main__":
    main()
