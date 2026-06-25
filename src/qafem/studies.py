"""Convergence studies for the classical baseline (Phase 1).

Two studies, deliberately separated because the total error is ``~ C_h·h + C_Δt·Δt`` and one term
masks the other unless isolated:

* :func:`spatial_study` -- fix a small Δt and refine ``h``; the L²(0,T;H¹) energy error shows the
  expected ``O(h)`` (P1 in the H¹ norm).
* :func:`temporal_self_convergence` -- fix a fine mesh and refine Δt, comparing each run to a
  tiny-Δt reference on the *same* mesh.  This removes the spatial error floor and exposes the pure
  backward-Euler ``O(Δt)`` rate.

Both the driver script and the tests call these, so the convergence logic lives in one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from qafem.fem.assembly import assemble_mass
from qafem.fem.mesh import unit_square_mesh
from qafem.fem.spaces import FunctionSpace, mesh_size
from qafem.norms import EnergyNormAccumulator
from qafem.problem import GaussianHotspot
from qafem.timestepping import BackwardEulerHeat


@dataclass(frozen=True)
class SpatialPoint:
    h: float
    n_dofs: int
    energy_error: float
    linf_l2_error: float


@dataclass(frozen=True)
class TemporalPoint:
    dt: float
    l2_diff: float


def spatial_study(
    problem: GaussianHotspot,
    *,
    T: float,
    refinements: Sequence[int],
    n_steps: int,
    intorder: int = 4,
) -> list[SpatialPoint]:
    """Refine ``h`` at fixed (small) Δt = T/n_steps; report the energy-norm error per mesh."""
    points: list[SpatialPoint] = []
    for nref in refinements:
        mesh = unit_square_mesh(nref)
        space = FunctionSpace.p1(mesh, intorder=intorder)
        acc = EnergyNormAccumulator(space, problem, dt=T / n_steps)
        BackwardEulerHeat(problem, space).solve(T=T, num_steps=n_steps, observer=acc)
        points.append(
            SpatialPoint(
                h=mesh_size(mesh),
                n_dofs=space.n_dofs,
                energy_error=acc.energy_error,
                linf_l2_error=acc.linf_l2_error,
            )
        )
    return points


def _final_state(solver: BackwardEulerHeat, T: float, n_steps: int) -> NDArray[np.floating]:
    store: dict[int, NDArray[np.floating]] = {}

    def obs(n: int, t: float, u: NDArray[np.floating]) -> None:
        if n == n_steps:
            store[n] = u.copy()

    solver.solve(T=T, num_steps=n_steps, observer=obs)
    return store[n_steps]


def temporal_self_convergence(
    problem: GaussianHotspot,
    *,
    T: float,
    n_refine: int,
    step_counts: Sequence[int],
    ref_steps: int,
    intorder: int = 4,
) -> list[TemporalPoint]:
    """Fix the mesh; compare each Δt run to a ``ref_steps`` reference, in the (mass) L² norm at T.

    ``ref_steps`` should be a multiple of every entry in ``step_counts`` (so final times coincide).
    """
    mesh = unit_square_mesh(n_refine)
    space = FunctionSpace.p1(mesh, intorder=intorder)
    solver = BackwardEulerHeat(problem, space)
    M = assemble_mass(space)

    def l2(v: NDArray[np.floating]) -> float:
        return float(np.sqrt(v @ (M @ v)))

    u_ref = _final_state(solver, T, ref_steps)
    points: list[TemporalPoint] = []
    for n_steps in step_counts:
        u = _final_state(solver, T, n_steps)
        points.append(TemporalPoint(dt=T / n_steps, l2_diff=l2(u - u_ref)))
    return points
