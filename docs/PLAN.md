# Project plan — Adaptive quantum FEM with a posteriori error estimation for the 2D heat equation

**Goal.** Port the architecture of Fressart, Nowak & Spillane, *"Adaptive mesh refinement quantum
algorithm for Maxwell's equations"* (arXiv:2504.01646) from time-harmonic Maxwell to the **2D heat
equation on the unit square**. The classical adaptive loop SOLVE → ESTIMATE → MARK → REFINE is kept,
but the residual-based a posteriori error indicators are evaluated as block-encoded expectation values
`(1/α)·Re⟨ψ|M|ψ⟩` of the FEM solution state produced by a quantum linear-system solver.

This document is the contract for the build. It states (1) the stack decision, (2) what genuinely
differs from the Maxwell paper, (3) the `u^{n-1}` carry-over question, and (4) the phased plan with
exit criteria. The mathematics lives in [`math.md`](math.md).

---

## 0. Stack decision — read this first (open for review)

The brief proposes **DOLFINx (FEniCSx)** for the classical FEM/adaptivity. After probing the
environment I am **recommending `scikit-fem` instead**, behind a thin `fem/` module boundary so the
choice is reversible. Rationale:

| Criterion | DOLFINx | scikit-fem (chosen) |
|---|---|---|
| Install on this box | C++/MPI/PETSc stack; conda-forge only, heavy; no reliable pip wheels | Pure Python, `pip install scikit-fem`; deps (numpy/scipy) already present |
| **Explicit local element matrices `M_K`, `K_K`** | Awkward — you write UFL, it assembles globally | First-class: `assemble` exposes per-element matrices directly |
| **Interior-facet jump assembly** (the `[κ∂ₙuₕ]` term) | Requires custom UFL `dS` measures | Native `FacetBasis`/interior-facet forms |
| Adaptive triangle refinement | Available (`refine`) | Available (`adaptive_theta` / RGB refinement) |
| Parallel / large-scale performance | Excellent (not needed here) | Single-node only (fine for a unit-square prototype) |
| Thesis familiarity | Standard, widely cited | Less famous |

The decisive factors are the **two middle rows**: Phase 4's quantum reformulation needs the residual
indicator expressed in *explicit, sparse, local* matrices `M_K`, `K_K`, `M_e` to feed FABLE
block-encodings (see [`math.md`](math.md) §5). scikit-fem hands those to us; DOLFINx hides them. For a
prototype whose novelty is the quantum estimator (not FEM performance), the transparency wins. The only
real cost is fame — and the FEM here is scaffolding, not a contribution.

**If George prefers DOLFINx**, the only code that changes is `src/qafem/fem/` (mesh, assembly, spaces);
everything downstream consumes plain `scipy.sparse` matrices and numpy vectors. Flagged for review.

Quantum layer is unchanged from the brief: **Qiskit + FABLE**, with the linear solver behind a
swappable interface (`solvers/base.py`) that wraps either VQLS (`vqls-prototype`) **or** a
non-variational QLSP emulator.

---

## 1. What genuinely differs from the Maxwell paper (do not transfer verbatim)

Tagged `[Δ-PARABOLIC]` in code wherever these bite.

1. **Time-dependent ⇒ a linear solve per step.** Maxwell solves one indefinite system. We do
   method-of-lines + backward Euler, so there is a fresh solve `(M/Δtₙ + K) uⁿ = (M/Δtₙ)uⁿ⁻¹ + Fⁿ`
   at every step. The quantum cost is multiplied by the number of steps; amortising the block-encoding
   of the (constant, if Δt fixed) operator across steps is a design lever Maxwell does not have.
2. **The operator is SPD, not indefinite/non-Hermitian.** `A = M/Δt + K` is real, symmetric,
   **positive definite**. This is *much* friendlier for QLSA: Hermitian ⇒ no dilation needed for block
   encoding, and VQLS / HHL-style methods behave well. Maxwell's operator forces a Hermitian dilation;
   we skip it. κ(A) ~ 1 + O(Δt/h²) — conditioning is driven by the parabolic CFL-like ratio, which we
   must track because QLSA cost scales with κ.
3. **H¹-conforming P1 Lagrange, not H(curl) Nédélec.** DoFs live on vertices, not edges. The
   residual indicator uses **normal-flux jumps `[κ∂ₙuₕ]` across interior edges**, not tangential-trace
   jumps. The interior element residual loses its Laplacian term (P1 ⇒ ∇²uₕ|_K = 0), leaving only the
   data term `fⁿ − (uₕⁿ−uₕⁿ⁻¹)/Δtₙ`.
4. **Two indicators, not one.** A **spatial** indicator `η_{S,K}` (Verfürth-style residual) *and* a
   **temporal** indicator `η_T ∝ √Δtₙ ‖∇(uₕⁿ−uₕⁿ⁻¹)‖`. Marking and refinement must balance both:
   refining the mesh is futile if the time error dominates, and vice versa.
5. **`uⁿ⁻¹` couples the steps** — it appears in the RHS, in the temporal indicator, and in the cross
   terms `(uⁿ⁻¹)†M_K uⁿ` of the expanded spatial indicator. Classically free; quantum-mechanically this
   is the central new bottleneck (no-cloning, re-preparation cost). See §2.

## 2. The `uⁿ⁻¹` carry-over question (first-class; decision deferred to Phase 4)

A QLSA returns `uⁿ` as a *quantum state* `|uⁿ⟩` (amplitude-encoded, up to a norm we estimate
separately). Step `n+1` needs `uⁿ⁻¹ ≡ uⁿ` in three places: the RHS `(M/Δt)uⁿ`, the temporal indicator
`‖∇(uⁿ−uⁿ⁻¹)‖`, and the cross term `(uⁿ⁻¹)†M_K uⁿ`. We cannot copy the state. Options, with costs —
**to be evaluated empirically in Phase 4, not pre-judged here**:

- **(A) Classical read-out + re-prepare.** Tomograph `|uⁿ⟩` to a classical vector (cost ~O(N/ε²) or
  worse), then build a fresh state-prep unitary for step n+1. Defeats the asymptotic quantum advantage
  but is the honest baseline and trivially correct; good for the Phase-4 correctness check.
- **(B) Classical surrogate for the RHS only.** Keep a cheap classical approximation of `uⁿ⁻¹` (e.g.
  coarse-grid projection) for assembling the RHS and the cross/temporal terms, while the *solve* stays
  quantum. Bounds the re-prep cost; introduces a controllable surrogate error to characterise.
- **(C) Coherent carry-over.** Feed `|uⁿ⟩` directly as the initial state of the next block-encoded
  solve (LCU/Chebyshev or a fixed-point amplitude pipeline), never collapsing it. Closest to a true
  quantum advantage; hardest to emulate faithfully and the place the parabolic problem is genuinely
  novel relative to Maxwell.

Deliverable in Phase 4: a short written cost comparison (A) vs (B) vs (C) with the emulated numbers,
then a pick. **Stop and surface to George before committing to (C).**

## 3. Phased plan & exit criteria

- **Phase 1 — runnable classical baseline.** ✅ *this milestone.* Backward-Euler P1 heat solver on a
  uniform mesh, manufactured solution, validated. *Exit:* observed `O(h)` in the L²(0,T;H¹) energy norm
  and `O(Δt)` in time, matching theory; tests green.
- **Phase 2 — estimators.** Implement `η_{S,K}` and `η_T` from the *single* form definitions in
  `estimators/forms.py`. *Exit:* effectivity index `η/‖u−uₕ‖` bounded above & below, stable under
  refinement (reliability & efficiency shown empirically, per step).
- **Phase 3 — adaptive loop.** Dörfler (bulk) + maximum marking with parameter θ; SOLVE→ESTIMATE→
  MARK→REFINE. *Exit:* log-log convergence figure, adaptive vs uniform (cf. paper Fig. 11); adaptive
  recovers the better rate (error vs #DoFs) as the Gaussian sharpens.
- **Phase 4 — quantum estimator layer.** Same `η` forms evaluated via FABLE block-encodings + Hadamard
  tests behind the solver interface. *First target: noise-FREE emulation reproducing the classical
  indicators EXACTLY* (correctness check). Resolve the `uⁿ⁻¹` carry-over (§2). *Exit:* quantum η points
  overlay the classical convergence curve to machine precision in the noiseless limit.
- **Phase 5 — sampling-cost characterisation.** How shot noise on the Hadamard tests propagates into η;
  confirm empirical `ε⁻²` scaling; locate the shot budget at which estimator noise overtakes the
  discretisation error. *Exit:* honest cost plot + written finding.

## 4. Working conventions

- Start each phase with the minimal thing that runs; refine; tests alongside.
- **One definition of the η algebra** shared by classical and quantum estimators (`estimators/forms.py`).
- Typed Python, `pytest`, pinned env (`environment.yml` + `requirements.txt`).
- Mirror `PROJECT_STATUS.md` into the Notion project hub (Notion is the source of truth).
- Every figure/number traceable to provenance (repo · commit · script · inputs).
