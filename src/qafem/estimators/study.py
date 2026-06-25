"""Reliability / efficiency study for the residual estimator.

Accumulates, over a backward-Euler run, the global estimator and the *true* error in the same
L2(0,T;H1) energy norm, so we can report the **effectivity index**

    I_eff = eta / ||u - u_h||_E ,   eta^2 = sum_n Dt_n ( eta_{S,n}^2 + ||grad(u^n - u^{n-1})||^2 ).

A reliable + efficient estimator has ``I_eff`` bounded above and below and **stable under
refinement** (it need not be ~1; residual-estimator constants are generic).  The exact solution
enters only the *yardstick* ``||u-u_h||_E`` -- never the estimator (it is genuinely a posteriori).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from qafem.fem.assembly import assemble_stiffness
from qafem.fem.mesh import unit_square_mesh
from qafem.fem.spaces import FunctionSpace, mesh_size
from qafem.estimators.spatial import spatial_indicator_sq
from qafem.estimators.temporal import temporal_indicator_sq
from qafem.norms import h1_seminorm_error_sq
from qafem.problem import GaussianHotspot
from qafem.timestepping import BackwardEulerHeat


@dataclass
class IndicatorAccumulator:
    """Step observer accumulating the estimator and the true error over a time-stepping run."""

    space: FunctionSpace
    problem: GaussianHotspot
    dt: float
    kappa: float = 1.0
    _prev: NDArray[np.floating] | None = None
    _eta_s2: float = 0.0
    _eta_t2: float = 0.0
    _err2: float = 0.0
    per_step: list[tuple[float, float, float]] = field(default_factory=list)  # (t, eta_S,n, err_n)

    def __post_init__(self) -> None:
        self._K = assemble_stiffness(self.space, kappa=self.problem.kappa)

    def __call__(self, n: int, t: float, u: NDArray[np.floating]) -> None:
        if self._prev is not None:
            eta_sk = spatial_indicator_sq(self.space, self.problem, u, self._prev, t, self.dt,
                                          self.problem.kappa)
            eta_s2_n = float(eta_sk.sum())

            def grad_at_t(x: NDArray[np.floating], y: NDArray[np.floating]):  # noqa: ANN202
                return self.problem.grad_u(x, y, t)

            err2_n = h1_seminorm_error_sq(self.space, u, grad_at_t)
            self._eta_s2 += self.dt * eta_s2_n
            self._eta_t2 += temporal_indicator_sq(u, self._prev, self.dt, self._K)
            self._err2 += self.dt * err2_n
            self.per_step.append((t, float(np.sqrt(eta_s2_n)), float(np.sqrt(err2_n))))
        self._prev = u.copy()

    @property
    def eta_spatial(self) -> float:
        return float(np.sqrt(self._eta_s2))

    @property
    def eta_temporal(self) -> float:
        return float(np.sqrt(self._eta_t2))

    @property
    def eta_total(self) -> float:
        return float(np.sqrt(self._eta_s2 + self._eta_t2))

    @property
    def true_error(self) -> float:
        return float(np.sqrt(self._err2))

    @property
    def effectivity(self) -> float:
        e = self.true_error
        return self.eta_total / e if e > 0 else float("nan")


@dataclass(frozen=True)
class EffectivityPoint:
    h: float
    n_dofs: int
    eta_spatial: float
    eta_temporal: float
    eta_total: float
    true_error: float
    effectivity: float


def effectivity_study(
    problem: GaussianHotspot, *, T: float, refinements, n_steps: int, intorder: int = 4,
) -> list[EffectivityPoint]:
    """Run the estimator over a uniform-refinement sequence; return the effectivity per mesh."""
    from qafem.solvers.classical import ClassicalSolver

    points: list[EffectivityPoint] = []
    for nref in refinements:
        space = FunctionSpace.p1(unit_square_mesh(nref), intorder=intorder)
        acc = IndicatorAccumulator(space, problem, dt=T / n_steps)
        BackwardEulerHeat(problem, space, solver=ClassicalSolver()).solve(
            T=T, num_steps=n_steps, observer=acc)
        points.append(EffectivityPoint(
            h=mesh_size(space.mesh), n_dofs=space.n_dofs, eta_spatial=acc.eta_spatial,
            eta_temporal=acc.eta_temporal, eta_total=acc.eta_total,
            true_error=acc.true_error, effectivity=acc.effectivity))
    return points
