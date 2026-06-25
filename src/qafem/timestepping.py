"""Backward-Euler time stepping for the P1 heat equation.

Step ``n`` solves ``A uⁿ = (M/Δt) uⁿ⁻¹ + Fⁿ`` with ``A = M/Δt + K`` (SPD).  Time-dependent
Dirichlet data ``g(t) = u(·,t)|∂Ω`` is imposed by static condensation: the interior-interior block
``A_II`` is constant for a fixed step, so the solver factorizes it **once** and reuses it across all
steps (see ``solvers/base.py``).

`[Δ-PARABOLIC]` ``uⁿ⁻¹`` enters every RHS -- classically free, but the carry-over bottleneck of the
quantum version (``docs/PLAN.md`` §2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from qafem.fem.assembly import assemble_load, assemble_mass, assemble_stiffness
from qafem.fem.spaces import FunctionSpace
from qafem.problem import GaussianHotspot
from qafem.solvers.base import LinearSolver
from qafem.solvers.classical import ClassicalSolver

StepObserver = Callable[[int, float, NDArray[np.floating]], None]


@dataclass(frozen=True)
class Solution:
    """Final-time state and the time grid."""

    times: NDArray[np.floating]
    u_final: NDArray[np.floating]
    dt: float
    n_dofs: int


class BackwardEulerHeat:
    """Backward-Euler P1 solver for the manufactured heat problem."""

    def __init__(
        self,
        problem: GaussianHotspot,
        space: FunctionSpace,
        solver: LinearSolver | None = None,
    ) -> None:
        self.problem = problem
        self.space = space
        self.solver = solver if solver is not None else ClassicalSolver()
        self.M = assemble_mass(space)
        self.K = assemble_stiffness(space, kappa=problem.kappa)

        all_dofs = np.arange(space.n_dofs)
        self.D = space.boundary_dofs
        self.I = np.setdiff1d(all_dofs, self.D, assume_unique=False)

    def _initial_state(self) -> NDArray[np.floating]:
        # Nodal interpolant of u0; boundary DoFs already carry the exact t=0 trace.
        return self.space.interpolate(self.problem.u0)

    def solve(
        self,
        T: float,
        num_steps: int,
        observer: StepObserver | None = None,
    ) -> Solution:
        dt = T / num_steps
        A = (self.M / dt + self.K).tocsr()
        A_II = A[self.I][:, self.I]
        A_IB = A[self.I][:, self.D]
        factor = self.solver.prepare(A_II)

        u = self._initial_state()
        if observer is not None:
            observer(0, 0.0, u)

        Mdt = self.M / dt
        for n in range(1, num_steps + 1):
            t = n * dt
            uD = self.space.boundary_values(lambda x, y: self.problem.u(x, y, t))
            F = assemble_load(self.space, lambda x, y: self.problem.source(x, y, t))
            b = Mdt @ u + F
            rhs_I = b[self.I] - A_IB @ uD
            u_I = factor.solve(rhs_I)

            u = np.empty(self.space.n_dofs)
            u[self.I] = u_I
            u[self.D] = uD
            if observer is not None:
                observer(n, t, u)

        times = np.linspace(0.0, T, num_steps + 1)
        return Solution(times=times, u_final=u, dt=dt, n_dofs=self.space.n_dofs)
