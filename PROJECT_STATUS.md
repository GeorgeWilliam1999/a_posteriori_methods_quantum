# Project status — Adaptive quantum FEM (2D heat equation)

Mirrors the Notion project hub (Notion is the source of truth). Update both together.

| Field | Value |
|---|---|
| Status | Active — Phase 1 complete |
| Institution | LHCb / quantum (PhD, George Scriven) |
| Started | 2026-06-25 |
| Source paper | Fressart, Nowak, Spillane — arXiv:2504.01646 (Maxwell → heat eq.) |
| Classical stack | scikit-fem 12.0.2 (see PLAN §0; open for review) + scipy/numpy |
| Quantum stack | Qiskit 2.4.1 + FABLE + VQLS/QLSP emulator (Phase 4) |
| Env | conda env `qafem`, Python 3.12; pins in `requirements.txt` |

## Phase tracker

| Phase | Description | State | Exit criterion |
|---|---|---|---|
| 1 | Classical backward-Euler P1 baseline + MMS validation | **DONE** | O(h) energy + O(Δt); tests green ✅ |
| 2 | Residual indicators η_{S,K}, η_T (single algebra source) | scaffolded | reliability/efficiency band shown |
| 3 | Adaptive loop (Dörfler/max marking, θ) | scaffolded | adaptive-vs-uniform log-log fig |
| 4 | Quantum estimator layer (FABLE + Hadamard tests) | scaffolded | noiseless quantum η = classical η |
| 5 | Sampling-cost characterisation (shot noise → η) | planned | ε⁻² cost plot + finding |

## Phase-1 results (this milestone)

- Spatial: observed rate ≈ **0.92 → 1.0** in `‖u−u_h‖_{L²(0,T;H¹)}` (h: 0.35 → 0.044). Theory O(h). ✅
- Temporal: observed rate ≈ **1.05** (self-convergence, fixed mesh, ref Δt=T/1280). Theory O(Δt). ✅
- Local element matrices reproduce global assembly to 1e-12 (Phase-4 prerequisite). ✅
- Tests: 13 passed.

Provenance: repo `a_posteriori_methods_quantum` @ `6664281` (initial Phase-1 commit) · script
`scripts/run_baseline.py` / notebook `notebooks/phase1_lesson.ipynb` · figures
`outputs/phase1_{spatial,temporal}_convergence.png`. Trust = Provisional (George sets Verified).

## Open questions for George

1. **FEM backend**: scikit-fem (recommended, PLAN §0) vs DOLFINx — confirm before Phase 2.
2. **`uⁿ⁻¹` carry-over** (PLAN §2): decision deferred to Phase 4; option (C) coherent carry-over
   needs a go/no-go.
