"""Backward-Euler baseline: a fast smoke solve, plus the headline convergence rates
(O(h) in the L²(0,T;H¹) energy norm, O(Δt) in time)."""

from __future__ import annotations

import numpy as np
import pytest

from qafem.problem import GaussianHotspot
from qafem.studies import spatial_study, temporal_self_convergence
from qafem.timestepping import BackwardEulerHeat
from qafem.fem.mesh import unit_square_mesh
from qafem.fem.spaces import FunctionSpace
from qafem.norms import EnergyNormAccumulator
from qafem.viz.convergence import observed_rate


def test_solve_runs_and_error_is_finite(moving_problem: GaussianHotspot) -> None:
    space = FunctionSpace.p1(unit_square_mesh(3), intorder=4)
    acc = EnergyNormAccumulator(space, moving_problem, dt=0.5 / 10)
    sol = BackwardEulerHeat(moving_problem, space).solve(T=0.5, num_steps=10, observer=acc)
    assert sol.u_final.shape == (space.n_dofs,)
    assert np.isfinite(acc.energy_error) and acc.energy_error > 0.0
    assert np.isfinite(acc.linf_l2_error) and acc.linf_l2_error > 0.0


def test_dirichlet_boundary_matches_exact_trace(moving_problem: GaussianHotspot) -> None:
    space = FunctionSpace.p1(unit_square_mesh(3), intorder=4)
    solver = BackwardEulerHeat(moving_problem, space)
    captured: dict[str, np.ndarray] = {}

    def obs(n: int, t: float, u: np.ndarray) -> None:
        if n == 5:
            bx, by = space.doflocs[:, space.boundary_dofs]
            captured["err"] = u[space.boundary_dofs] - moving_problem.u(bx, by, t)

    solver.solve(T=0.5, num_steps=5, observer=obs)
    assert np.allclose(captured["err"], 0.0, atol=1e-12)


@pytest.mark.slow
def test_spatial_rate_is_order_h(moving_problem: GaussianHotspot) -> None:
    pts = spatial_study(moving_problem, T=1.0, refinements=[2, 3, 4, 5], n_steps=400)
    rate = observed_rate([p.h for p in pts], [p.energy_error for p in pts])
    assert 0.9 < rate < 1.3, f"expected O(h)~1.0 in energy norm, got {rate:.2f}"


@pytest.mark.slow
def test_temporal_rate_is_order_dt(moving_problem: GaussianHotspot) -> None:
    pts = temporal_self_convergence(
        moving_problem, T=1.0, n_refine=5, step_counts=[20, 40, 80, 160], ref_steps=1280
    )
    rate = observed_rate([p.dt for p in pts], [p.l2_diff for p in pts])
    assert 0.85 < rate < 1.2, f"expected O(Δt)~1.0 (backward Euler), got {rate:.2f}"
