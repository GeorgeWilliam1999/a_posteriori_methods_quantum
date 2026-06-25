"""Manufactured solution for the 2D heat equation.

Method of manufactured solutions (MMS): we *choose* the exact solution ``u`` and derive the
source ``f`` and initial data ``u0`` analytically, so the discretisation error is known exactly.

Exact solution (a localized Gaussian hot-spot whose centre ``c(t)`` drifts slowly):

    u(x, y, t) = exp( -|x - c(t)|^2 / (2*sigma^2) )

with ``c(t) = (cx0 + R*cos(omega*t), cy0 + R*sin(omega*t))``.  Setting ``R = 0`` gives a static
centre (``d/dt u = 0``), useful as a sanity check but it does NOT exercise temporal accuracy.

Derived data (constant kappa); see ``docs/math.md`` §2 for the algebra:

    grad u = -(u/sigma^2) (x - c)
    Laplacian u = u * ( rho/sigma^4 - 2/sigma^2 ),    rho = |x - c|^2
    d/dt u = (u/sigma^2) * [ (x-cx)*cx' + (y-cy)*cy' ]
    f = d/dt u - kappa * Laplacian u
    u0 = u(., 0)

All field methods accept numpy arrays of any broadcastable shape (scikit-fem passes quadrature
coordinates with shape ``(ndim, nelems, nqp)``), and return arrays of the same shape.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]


@dataclass(frozen=True)
class GaussianHotspot:
    """Manufactured Gaussian solution of the heat equation on the unit square.

    Parameters
    ----------
    sigma:
        Gaussian width.  Smaller sigma -> sharper feature -> adaptivity pays off more.
    kappa:
        Constant diffusion coefficient (Phase 1 uses a scalar; piecewise-constant kappa
        is a Phase-2+ generalisation).
    radius:
        Radius ``R`` of the circular path of the centre.  ``R = 0`` => static centre.
    omega:
        Angular speed of the centre's path.
    center0:
        Path centre ``(cx0, cy0)``; defaults to the middle of the box.
    """

    sigma: float = 0.1
    kappa: float = 1.0
    radius: float = 0.15
    omega: float = 1.0
    center0: tuple[float, float] = (0.5, 0.5)

    # --- centre path -----------------------------------------------------------------
    def center(self, t: float) -> tuple[float, float]:
        cx0, cy0 = self.center0
        return (
            cx0 + self.radius * np.cos(self.omega * t),
            cy0 + self.radius * np.sin(self.omega * t),
        )

    def center_velocity(self, t: float) -> tuple[float, float]:
        return (
            -self.radius * self.omega * np.sin(self.omega * t),
            self.radius * self.omega * np.cos(self.omega * t),
        )

    # --- fields ----------------------------------------------------------------------
    def u(self, x: FloatArray, y: FloatArray, t: float) -> FloatArray:
        cx, cy = self.center(t)
        rho = (x - cx) ** 2 + (y - cy) ** 2
        return np.exp(-rho / (2.0 * self.sigma**2))

    def grad_u(self, x: FloatArray, y: FloatArray, t: float) -> tuple[FloatArray, FloatArray]:
        cx, cy = self.center(t)
        u = self.u(x, y, t)
        s2 = self.sigma**2
        return (-u * (x - cx) / s2, -u * (y - cy) / s2)

    def source(self, x: FloatArray, y: FloatArray, t: float) -> FloatArray:
        """Right-hand side ``f = d/dt u - kappa * Laplacian u``."""
        cx, cy = self.center(t)
        cxp, cyp = self.center_velocity(t)
        u = self.u(x, y, t)
        s2 = self.sigma**2
        rho = (x - cx) ** 2 + (y - cy) ** 2
        dudt = (u / s2) * ((x - cx) * cxp + (y - cy) * cyp)
        laplacian = u * (rho / s2**2 - 2.0 / s2)
        return dudt - self.kappa * laplacian

    def u0(self, x: FloatArray, y: FloatArray) -> FloatArray:
        return self.u(x, y, 0.0)
