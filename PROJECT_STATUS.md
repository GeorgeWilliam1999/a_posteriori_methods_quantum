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
| 2 | Residual indicators η_{S,K}, η_T (single algebra source) | **DONE** | effectivity 5.7±0.1 stable; quantum η_S = classical (3e-15) ✅ |
| 3 | Adaptive loop (Dörfler/max marking, θ) | scaffolded | adaptive-vs-uniform log-log fig |
| 4 | Quantum estimator layer (block-encoding + Hadamard tests) | **core DONE** | noiseless quantum form = classical (1e-16) ✅ |
| 5 | Sampling-cost characterisation (shot noise → η) | **previewed** | ε⁻² shown; shot-vs-discretisation crossover ✅ |

## Phase-1 results (this milestone)

- Spatial: observed rate ≈ **0.92 → 1.0** in `‖u−u_h‖_{L²(0,T;H¹)}` (h: 0.35 → 0.044). Theory O(h). ✅
- Temporal: observed rate ≈ **1.05** (self-convergence, fixed mesh, ref Δt=T/1280). Theory O(Δt). ✅
- Local element matrices reproduce global assembly to 1e-12 (Phase-4 prerequisite). ✅
- Tests: 13 passed.

Provenance: repo `a_posteriori_methods_quantum` @ `6664281` (initial Phase-1 commit) · script
`scripts/run_baseline.py` / notebook `notebooks/01_classical_heat_fem.ipynb` · figures
`outputs/phase1_{spatial,temporal}_convergence.png`. Trust = Provisional (George sets Verified).

## Quantum layer (Phases 4-5, core)

`src/qafem/quantum/`: explicit Hermitian **block-encoding** (top-left block = B/α to 1e-16),
**Hadamard-test** estimation of the indicator bilinear forms (`u^T B u`, cross, via `qiskit` 2.4.1),
and an emulated ideal-QLSA solver that is a drop-in for the classical one. Three lesson notebooks:
`01_classical` · `02_quantum` (mirror) · `03_classical_vs_quantum` (compare). Key empirical findings:
noiseless quantum forms reproduce the classical ones exactly (1e-16); shot noise scales `ε⁻²`; and the
**physical** indicator's sampling error is amplified by `‖u‖²α` (grows ~`h⁻²` on refinement), so it
overtakes the O(h) discretisation error below a shot-budget-dependent crossover mesh — the honest cost
finding. FABLE pip pkg won't build on qiskit 2.x → explicit dilation used (cleaner, exact). Tests: 23
green; ruff+mypy clean. Trust = Provisional.

**Max system size** (`scripts/quantum_scaling.py`, 28-core/250 GB; total qubits = ⌈log₂N⌉+2):
real qiskit **circuit ≤ 7 qubits** (N=25; gate-synthesis wall); exact dense **block-encoding ≤ 15**
(N=4225, 41 s; eigh/dense-U wall); **sampling emulation ≤ 19+** (N=66049, 22 s; bounded by the
classical FEM solve). Write-up: `docs/writeup_quantum_estimator.md` (+ fig `docs/figs/quantum_scaling.png`).

## Phase 2 (residual indicators) — done

`src/qafem/estimators/`: spatial η_{S,K} (data residual + normal-flux jump, direct quadrature + facet
connectivity) and temporal η_T, genuinely a posteriori (computed from u_h + f only). **Reliability /
efficiency:** effectivity index η/‖u−u_h‖_E = **5.73 ± 0.08**, bounded and stable over h: 0.35→0.022
(notebook 04 §B). **Form expansion** (η_S² as global bilinear/linear/constant forms via the jump
matrix J and G_jump=JᵀD_{h}J) cross-checked == direct per-element sum. **Genuine quantum check:** the
*real* residual η_S² evaluated through block-encoded Hadamard tests = classical to **3e-15** (replaces
the energy-form proxy of notebooks 02/03). Added `quantum_linear` (overlap form). Marking finding
(04 §E): shot noise on the *local* η_{S,K} scrambles the Dörfler ranking — ~1e12 shots needed to mark
correctly at N=1089, vs the far more robust global η_S. Notebook `04_a_posteriori_indicators.ipynb`.
Tests: 30 green; ruff+mypy clean. Trust = Provisional. Phase 3 (adaptive loop) is the natural next step.

## Open questions for George

1. **FEM backend**: scikit-fem (recommended, PLAN §0) vs DOLFINx — confirm before Phase 2.
2. **`uⁿ⁻¹` carry-over** (PLAN §2): decision deferred to Phase 4; option (C) coherent carry-over
   needs a go/no-go.
