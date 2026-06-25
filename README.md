# Adaptive quantum FEM with a posteriori error estimation — 2D heat equation

A prototype porting the architecture of Fressart, Nowak & Spillane, *"Adaptive mesh refinement
quantum algorithm for Maxwell's equations"* (arXiv:2504.01646) from time-harmonic Maxwell to the
**2D heat equation**. The classical adaptive loop SOLVE → ESTIMATE → MARK → REFINE is retained, but
the residual-based a posteriori error indicators are evaluated as block-encoded expectation values of
the FEM solution state produced by a quantum linear-system solver.

> **Status: Phase 1 complete** — runnable, validated classical baseline. Phases 2–5 are scaffolded
> (see [`docs/PLAN.md`](docs/PLAN.md)).

## Start here — the lesson notebooks

A three-part, self-contained lesson (maths derived inline, real `qafem` code, figures rendered):

1. [`notebooks/01_classical_heat_fem.ipynb`](notebooks/01_classical_heat_fem.ipynb) — **the classical
   method in depth**: manufactured solution → weak form → backward Euler → conditioning
   `κ(A)~Δt/h²` → assembly + local matrices → the a posteriori **bilinear forms** → `O(h)`/`O(Δt)`
   convergence.
2. [`notebooks/02_quantum_heat_fem.ipynb`](notebooks/02_quantum_heat_fem.ipynb) — **the quantum
   version** mirroring it: amplitude-encoded solution state, **block-encoded** operators,
   **Hadamard-test** estimation of the same forms (noiseless = classical, exactly), and the shot-noise
   `ε⁻²` scaling.
3. [`notebooks/03_classical_vs_quantum.ipynb`](notebooks/03_classical_vs_quantum.ipynb) — **compare &
   contrast**, mathematically (complexity table, where quantum can win) and empirically (noiseless
   overlay; the shot-noise-vs-discretisation crossover — the honest finding).
4. [`notebooks/04_a_posteriori_indicators.ipynb`](notebooks/04_a_posteriori_indicators.ipynb) — **the
   real residual indicators** η_{S,K}, η_T (Phase 2): reliability/efficiency (effectivity ≈ 5.7,
   stable), the form expansion, the genuine **quantum** evaluation of the real indicator (= classical
   to 3e-15), and how shot noise scrambles Dörfler marking.

## What's here now (Phase 1)

- Backward-Euler **P1** solver for the heat equation on the unit square, with a **moving Gaussian
  hot-spot** manufactured solution (method of manufactured solutions; exact error known).
- **Validated convergence**: `O(h)` in the L²(0,T;H¹) energy norm and `O(Δt)` for backward Euler
  (temporal self-convergence). See the figures in `outputs/` after running the driver.
- Explicit **local element matrices** `M_K`, `K_K`, cross-checked against the global assembly — the
  building blocks the Phase-4 quantum reformulation needs (see [`docs/math.md`](docs/math.md) §5).
- A **swappable linear-solver interface** (`solvers/base.py`) so the Phase-4 quantum solvers drop in
  without touching the FEM/estimator code.

## Why scikit-fem and not DOLFINx?

A deliberate, reversible choice — explicit local matrices and interior-facet jump assembly matter for
the quantum layer, and it installs cleanly here. Full rationale in [`docs/PLAN.md`](docs/PLAN.md) §0.
**Open for review.**

## Layout

```
src/qafem/
  problem.py            manufactured Gaussian solution (u, f, u0, grads)
  fem/                  scikit-fem backend: mesh, P1 space, assembly (+ local matrices)
  solvers/              swappable linear-solver interface; classical LU (Phase 1)
  timestepping.py       backward-Euler stepper (condensation, factorize-once)
  norms.py              L²/H¹ and L²(0,T;H¹) energy-norm error machinery
  studies.py            spatial + temporal convergence studies (shared by driver & tests)
  viz/                  log-log convergence plots
  estimators/           η_{S,K}, η_T residual indicators + form expansion + effectivity (Phase 2 ✓)
  adaptivity/           Dörfler/maximum marking + adaptive loop (Phase 3, scaffolded)
  quantum/              block-encoding, Hadamard-test estimation, emulated QLSA (Phases 4-5)
notebooks/              01 classical · 02 quantum · 03 compare (end-to-end lessons)
scripts/run_baseline.py     Phase-1 driver: rates + figures
scripts/quantum_scaling.py  benchmark: max testable system size per evaluation route
docs/writeup_quantum_estimator.md  initial write-up (quantum estimator + scaling limits)
tests/                  problem consistency, assembly, convergence rates
docs/PLAN.md, math.md   the plan (incl. Maxwell-vs-parabolic deltas) and the mathematics
```

## Setup & run

```bash
mamba env create -f environment.yml      # or: conda env create -f environment.yml
conda activate qafem
pip install -e .                         # editable install of the qafem package

pytest                                   # full suite incl. convergence-rate tests (~6 s)
pytest -m "not slow"                     # fast subset
python scripts/run_baseline.py           # prints rates, writes outputs/*.png
python scripts/run_baseline.py --quick   # coarser/faster
```

Exact pins are in `requirements.txt` (verified in the conda env `qafem`, Python 3.12).

## References

- Fressart, Nowak, Spillane, arXiv:2504.01646.
- Verfürth, *A posteriori error estimates for FE discretizations of the heat equation*, Calcolo 40 (2003).
- Eriksson & Johnson, *Adaptive FEM for parabolic problems I*, SIAM J. Numer. Anal. 28 (1991).
