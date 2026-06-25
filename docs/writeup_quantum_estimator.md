# Initial write-up — Block-encoded a posteriori error estimation for the 2D heat equation

**Project:** Adaptive quantum FEM with a posteriori error estimation (port of Fressart, Nowak &
Spillane, *Adaptive mesh refinement quantum algorithm for Maxwell's equations*,
[arXiv:2504.01646](https://arxiv.org/abs/2504.01646), from time-harmonic Maxwell to the parabolic
heat equation).
**Status / Trust:** Provisional (results below are reproduced and verified in-repo; *Verified* is
George's to set).
**Provenance:** repo `a_posteriori_methods_quantum` (code @ `6df23b1`; this write-up + benchmark in
the following commit) · package `src/qafem/quantum/` · benchmark `scripts/quantum_scaling.py` ·
notebooks `notebooks/0{1,2,3}_*.ipynb` · env `qafem` (Python 3.12, qiskit 2.4.1) on a 28-core /
250 GB host.

---

## 1. Introduction

Adaptive finite-element methods run the loop **SOLVE → ESTIMATE → MARK → REFINE**, where ESTIMATE
computes residual-based a posteriori error indicators $\eta_K$ on each element. The source paper
observes that these indicators are *bilinear forms in the FEM solution vector*, so if the solution is
produced by a quantum linear-system algorithm (QLSA) as an amplitude-encoded state $|u\rangle=u/\|u\|$,
each indicator can be read off as a **block-encoded expectation value** evaluated by a Hadamard test,

$$
u^\top B\,u \;=\; \|u\|^2\,\alpha\;\mathrm{Re}\langle\psi|\,U_B\,|\psi\rangle,
\qquad \big(\langle 0|_a U_B |0\rangle_a\big)=B/\alpha,\quad |\psi\rangle=|u\rangle .
$$

This write-up reports the first working version of that machinery for the heat equation: a classical
baseline, a quantum mirror, their head-to-head comparison, and — the focus of this round — the
**maximum system sizes we can actually test**.

## 2. Aims

1. Reduce the parabolic residual indicators to bilinear/linear/constant forms and evaluate them with a
   **block-encoding + Hadamard test**, sharing one algebra definition with the classical estimator.
2. **Correctness:** show the noiseless quantum estimate reproduces the classical indicator exactly.
3. **Cost:** characterise how shot noise enters ($\varepsilon^{-2}$) and where it overtakes the
   discretisation error.
4. **Reach:** determine the largest systems (qubit counts) we can emulate, and what sets the ceiling.

## 3. Method

**Classical baseline.** Backward-Euler P1 FEM for $\partial_t u-\nabla\!\cdot(\kappa\nabla u)=f$ on
$(0,1)^2$, manufactured moving-Gaussian solution (exact error known). Each step solves the SPD system
$A u^n=b^n$, $A=M/\Delta t+K$, with $\kappa(A)\sim 1+\Delta t/h^2$. Validated rates $O(h)$ (energy
norm) and $O(\Delta t)$ — see notebook 01.

**Quantum reduction.** Every indicator term is one of: a same-state quadratic $u^\top B u$
($B\in\{M,K,M_K\}$), the parabolic **cross/carry-over** $({u^{n-1}})^\top M u^n$, a linear $F^\top u$,
or a data constant (`docs/math.md` §5). For symmetric $B$ we build an exact one-ancilla **Hermitian
block-encoding** $U_B=\big[\begin{smallmatrix}B/\alpha & \sqrt{I-(B/\alpha)^2}\\ \sqrt{I-(B/\alpha)^2} &
-B/\alpha\end{smallmatrix}\big]$ and estimate the form by a Hadamard test. (FABLE is the scalable
gate-level synthesis of the same object; its pip package does not build against qiskit 2.x, so we use
the explicit dilation — exact and clearer at small scale.)

**Three evaluation routes** (`qafem.quantum`), with identical mathematics but different emulation cost:

* **circuit** — a genuine qiskit Hadamard-test circuit, statevector-simulated;
* **blockenc** — the exact noiseless value via the materialised dense $U_B$ (`quantum_quadratic`);
* **sampled** — draws from the *exact* Hadamard-test Bernoulli distribution using only a sparse
  mat-vec and $\|B\|_2$ (`sampled_quadratic`), for shot-noise/scaling studies on full-size systems.

The solve is mirrored by an `EmulatedQLSASolver` (ideal-QLSA stand-in) that drops into the classical
time-stepper through the shared `LinearSolver` interface.

**Benchmark.** `scripts/quantum_scaling.py` runs each route over increasing mesh refinement in
isolated processes with a per-trial wall-clock timeout, recording the largest feasible total qubit
count (= $\lceil\log_2 N\rceil+2$).

## 4. Results

**4.1 Correctness (noiseless = classical).** The block-encoding's top-left block equals $B/\alpha$ to
$\sim10^{-16}$ and $U_BU_B^\top=I$ to $\sim10^{-15}$. The noiseless Hadamard-test estimate reproduces
the classical forms $u^\top K u$, $u^\top M u$ and the cross term to **$\le 10^{-15}$** across all
meshes tested. The emulated QLSA solve is **bit-identical** to the classical solve (max diff $0$).

**4.2 Shot cost ($\varepsilon^{-2}$).** The Hadamard-test ancilla is Bernoulli, so the RMS error of a
finite-shot estimate scales as $N_{\rm shots}^{-1/2}$; the measured slope is **$-0.50$**. Reaching
additive accuracy $\varepsilon$ on one form costs $O(\varepsilon^{-2})$ shots.

**4.3 The honest cost finding.** Recovering the *physical* indicator from the normalised expectation
multiplies the $N_{\rm shots}^{-1/2}$ error by $\|u\|^2\alpha$ (block-encoding sub-normalisation
$\alpha=\|B\|_2$ times the discarded norm). Both factors **grow with refinement** — here
$\|u\|^2\alpha\sim h^{-2}$ — so at a fixed shot budget the sampling error on the indicator *rises* as
$h\to0$ while the discretisation error falls like $O(h)$. They cross at a budget-dependent mesh
$h^\*$; below it, refining is pointless without $\varepsilon^{-2}$ more shots (notebook 03 §3b).

**4.4 Maximum testable system size.** Measured on a 28-core / 250 GB host (per-trial timeout 120–200 s):

| route | what it simulates | **max total qubits** | $N$ (DoFs) | time | binding wall |
|---|---|---|---|---|---|
| circuit | real qiskit Hadamard-test circuit | **7** | 25 | 5 s | gate-synthesis of the dense $U_B$ ($\sim 4^k$ gates); even direct statevector evolution decomposes the controlled gate |
| blockenc | exact noiseless value via dense $U_B$ | **15** | 4225 | 41 s | eigendecomposition $O(8^n)$ + dense $U$ ($2.1$ GB at 15 qubits, $34$ GB at 17) |
| sampled | exact Hadamard-test distribution (sparse) | **19+** | 66049 | 22 s | the *classical* FEM solve/`eigsh`, not the quantum step |

The qubit budget itself is trivial ($\lceil\log_2 N\rceil+2$): even $N=10^6$ is $\sim$23 qubits. The
ceilings are entirely artefacts of **emulating** a quantum state on a classical computer — a real
device would treat all three regimes identically. The take-away for testing: use **sampled** for any
shot-noise/convergence study at scale, **blockenc** ($\le$15 qubits) to certify exact agreement, and
**circuit** ($\le$7 qubits) only to show a true circuit runs.

## 5. Conclusion and next steps

The architecture is **sound**: in the noiseless limit the quantum estimator is exactly the classical
one, and its primitives are exponentially lean in memory ($\log N$ qubits). But the advantage is
**conditional**. Three frictions, all quantified above, push back: per-form $\varepsilon^{-2}$
sampling; the $\|u\|^2\alpha$ amplification that makes finer meshes *noisier* at fixed budget; and the
parabolic **carry-over** $u^{n-1}$ (no cloning) that Maxwell never pays. Above all, the adaptive method
needs an indicator **per element** ($\sim N$ of them) — naively re-introducing the $O(N)$ factor the
QLSA was meant to avoid.

The decisive open question this codebase is built to probe: can the **MARK** step be done
*coherently* — amplitude amplification over high-$\eta_K$ elements, or estimating aggregate
functionals — so we never read all $N$ indicators? Concrete next steps:

1. ~~**Phase 2:** assemble the full $\eta_{S,K}$, $\eta_T$ and evaluate them rather than the
   representative $u^\top K u$.~~ **DONE** (notebook 04): the residual indicators are reliable and
   efficient (effectivity index $5.73\pm0.08$, stable under refinement), the real $\eta_S^2$ evaluated
   through block-encoded Hadamard tests equals the classical value to $3\times10^{-15}$, and the
   local-$\eta_K$/marking version of §4.3 is confirmed (shot noise scrambles the Dörfler ranking;
   $\sim10^{12}$ shots needed to mark correctly at $N=1089$). *So yes — the quantum estimator is
   genuinely a posteriori, on the real indicator, not a proxy.*
2. **Coherent marking:** prototype amplitude amplification on the indicator register.
3. **Real solve:** swap the emulated QLSA for VQLS (small systems) and a QSVT/LCU inversion to expose
   the $\kappa(A)\sim\Delta t/h^2$ dependence.
4. **FABLE / sparse block-encodings:** replace the dense dilation to lift the 15-qubit `blockenc`
   ceiling and report true circuit depths.

### Figures & reproduction

![Quantum estimator: wall-clock cost per evaluation vs total qubits, for the three routes](figs/quantum_scaling.png)

*Cost vs system size (`scripts/quantum_scaling.py`, 120 s/trial): `sampled` reaches 19 qubits
($N=66049$), `blockenc` walls at 15 ($N=4225$, dense-$U$ eigendecomposition), `circuit` at 7
($N=25$, gate synthesis). Total qubits $=\lceil\log_2 N\rceil+2$.*

- Notebooks 01 (classical) · 02 (quantum, incl. §F max-size demo) · 03 (compare; overlay + crossover).
- `pytest` (23 green), `ruff`, `mypy` all clean in env `qafem`.
