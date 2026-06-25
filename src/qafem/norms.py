"""Error norms against the manufactured solution.

The estimator (Phase 2+) is designed to control the **L²(0,T;H¹) energy norm**

    ‖v‖²_E := ∫₀ᵀ ‖∇v(·,t)‖²_{L²(Ω)} dt  ≈  Σₙ Δtₙ ‖∇v(·,tₙ)‖²_{L²(Ω)}    (right-rectangle rule)

so that is what we measure here.  We also expose the instantaneous L² and H¹-seminorm errors and the
L∞(0,T;L²) error for the full parabolic picture.  Spatial integrals use the space's quadrature
(``intorder``), which over-integrates the smooth manufactured fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from skfem import Functional

from qafem.fem.spaces import FunctionSpace
from qafem.problem import GaussianHotspot

ScalarField = Callable[[NDArray[np.floating], NDArray[np.floating]], NDArray[np.floating]]


def l2_error_sq(space: FunctionSpace, uh: NDArray[np.floating], exact: ScalarField) -> float:
    @Functional
    def integrand(w):  # type: ignore[no-untyped-def]
        x, y = w.x
        return (w["uh"] - exact(x, y)) ** 2

    return float(integrand.assemble(space.basis, uh=space.basis.interpolate(uh)))


def h1_seminorm_error_sq(
    space: FunctionSpace,
    uh: NDArray[np.floating],
    exact_grad: Callable[
        [NDArray[np.floating], NDArray[np.floating]],
        tuple[NDArray[np.floating], NDArray[np.floating]],
    ],
) -> float:
    @Functional
    def integrand(w):  # type: ignore[no-untyped-def]
        x, y = w.x
        gx, gy = w["uh"].grad
        ex, ey = exact_grad(x, y)
        return (gx - ex) ** 2 + (gy - ey) ** 2

    return float(integrand.assemble(space.basis, uh=space.basis.interpolate(uh)))


@dataclass
class EnergyNormAccumulator:
    """Step observer that accumulates the discrete L²(0,T;H¹) energy error and tracks L∞(L²).

    Pass an instance as the ``observer`` to :meth:`BackwardEulerHeat.solve`; afterwards read
    :attr:`energy_error` and :attr:`linf_l2_error`.
    """

    space: FunctionSpace
    problem: GaussianHotspot
    dt: float
    _energy_sq: float = 0.0
    _linf_l2: float = 0.0
    per_step: list[tuple[float, float]] = field(default_factory=list)  # (t, h1_err)

    def __call__(self, n: int, t: float, u: NDArray[np.floating]) -> None:
        h1_sq = h1_seminorm_error_sq(
            self.space, u, lambda x, y: self.problem.grad_u(x, y, t)
        )
        if n >= 1:  # right-rectangle rule excludes the t=0 endpoint
            self._energy_sq += self.dt * h1_sq
        l2 = np.sqrt(l2_error_sq(self.space, u, lambda x, y: self.problem.u(x, y, t)))
        self._linf_l2 = max(self._linf_l2, l2)
        self.per_step.append((t, np.sqrt(h1_sq)))

    @property
    def energy_error(self) -> float:
        """‖u − u_h‖_{L²(0,T;H¹ seminorm)}."""
        return float(np.sqrt(self._energy_sq))

    @property
    def linf_l2_error(self) -> float:
        """max_n ‖u(·,tₙ) − u_h^n‖_{L²(Ω)}."""
        return float(self._linf_l2)
