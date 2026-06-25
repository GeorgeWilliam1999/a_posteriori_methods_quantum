#!/usr/bin/env python
"""Phase-1 baseline driver: solve, validate convergence, and plot.

Runs the spatial (O(h), energy norm) and temporal (O(Δt), self-convergence) studies for the moving
Gaussian hot-spot, prints the observed rates, and writes a log-log convergence figure to
``outputs/``.

Usage:
    python scripts/run_baseline.py [--quick]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from qafem.problem import GaussianHotspot
from qafem.studies import spatial_study, temporal_self_convergence
from qafem.viz.convergence import ConvergenceSeries, observed_rate, plot_convergence

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase-1 backward-Euler P1 heat baseline.")
    parser.add_argument("--quick", action="store_true", help="coarser study (fast smoke run)")
    args = parser.parse_args()

    # Moving Gaussian: fast enough motion that the temporal error is non-trivial.
    problem = GaussianHotspot(sigma=0.15, kappa=1.0, radius=0.2, omega=2 * np.pi)
    T = 1.0

    refinements = [2, 3, 4] if args.quick else [2, 3, 4, 5]
    spatial_steps = 200 if args.quick else 400
    temporal_nref = 4 if args.quick else 5
    step_counts = [20, 40, 80] if args.quick else [20, 40, 80, 160]
    ref_steps = 640 if args.quick else 1280

    print(f"== Phase-1 baseline ==  T={T}, sigma={problem.sigma}, moving centre (omega={problem.omega:.3f})")

    print(f"\n[spatial] refine h, Δt=T/{spatial_steps} fixed  (energy norm L²(0,T;H¹))")
    sp = spatial_study(problem, T=T, refinements=refinements, n_steps=spatial_steps)
    for p in sp:
        print(f"   h={p.h:.4f}  ndofs={p.n_dofs:5d}  energy_err={p.energy_error:.4e}")
    rate_h = observed_rate([p.h for p in sp], [p.energy_error for p in sp])
    print(f"   --> observed spatial rate ≈ {rate_h:.2f}  (theory: 1.0)")

    print(f"\n[temporal] refine Δt, mesh fixed (nref={temporal_nref}), ref=T/{ref_steps}  (L² self-conv.)")
    tp = temporal_self_convergence(
        problem, T=T, n_refine=temporal_nref, step_counts=step_counts, ref_steps=ref_steps
    )
    for p in tp:
        print(f"   Δt={p.dt:.4f}  ||u_Δt - u_ref||_L2={p.l2_diff:.4e}")
    rate_dt = observed_rate([p.dt for p in tp], [p.l2_diff for p in tp])
    print(f"   --> observed temporal rate ≈ {rate_dt:.2f}  (theory: 1.0)")

    plot_convergence(
        [
            ConvergenceSeries([p.h for p in sp], [p.energy_error for p in sp], "spatial (energy)"),
        ],
        xlabel="mesh size h",
        ylabel=r"$\|u-u_h\|_{L^2(0,T;H^1)}$",
        title="Phase-1 baseline: spatial convergence (uniform mesh)",
        reference_orders=(1.0,),
        path=OUT / "phase1_spatial_convergence.png",
    )
    plot_convergence(
        [ConvergenceSeries([p.dt for p in tp], [p.l2_diff for p in tp], "temporal (self-conv.)")],
        xlabel=r"time step $\Delta t$",
        ylabel=r"$\|u_{\Delta t}-u_{\mathrm{ref}}\|_{L^2}$ at $t=T$",
        title="Phase-1 baseline: temporal convergence (backward Euler)",
        reference_orders=(1.0,),
        path=OUT / "phase1_temporal_convergence.png",
    )
    print(f"\nFigures written to {OUT}/")


if __name__ == "__main__":
    main()
