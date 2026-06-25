"""The manufactured solution must be self-consistent: the derived source ``f`` must equal
``∂ₜu − κΔu`` for the chosen ``u``.  We check the analytic derivatives against finite differences
so a sign error in ``problem.py`` cannot pass silently."""

from __future__ import annotations

import numpy as np

from qafem.problem import GaussianHotspot


def _grid() -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.2, 0.8, 7)
    x, y = np.meshgrid(xs, xs)
    return x, y


def test_gradient_matches_finite_difference() -> None:
    prob = GaussianHotspot(sigma=0.15, kappa=1.3, radius=0.2, omega=2 * np.pi)
    x, y = _grid()
    t = 0.37
    h = 1e-6
    gx, gy = prob.grad_u(x, y, t)
    gx_fd = (prob.u(x + h, y, t) - prob.u(x - h, y, t)) / (2 * h)
    gy_fd = (prob.u(x, y + h, t) - prob.u(x, y - h, t)) / (2 * h)
    assert np.allclose(gx, gx_fd, atol=1e-5)
    assert np.allclose(gy, gy_fd, atol=1e-5)


def test_source_is_consistent_with_pde() -> None:
    """f == ∂ₜu − κΔu, checked numerically (central diff in t, 5-point Laplacian in space)."""
    prob = GaussianHotspot(sigma=0.15, kappa=1.3, radius=0.2, omega=2 * np.pi)
    x, y = _grid()
    t = 0.41
    h, dt = 1e-5, 1e-6

    dudt = (prob.u(x, y, t + dt) - prob.u(x, y, t - dt)) / (2 * dt)
    lap = (
        prob.u(x + h, y, t)
        + prob.u(x - h, y, t)
        + prob.u(x, y + h, t)
        + prob.u(x, y - h, t)
        - 4 * prob.u(x, y, t)
    ) / h**2
    f_fd = dudt - prob.kappa * lap
    assert np.allclose(prob.source(x, y, t), f_fd, rtol=1e-3, atol=1e-4)


def test_static_centre_has_no_time_derivative() -> None:
    prob = GaussianHotspot(sigma=0.15, radius=0.0)
    x, y = _grid()
    dt = 1e-6
    dudt = (prob.u(x, y, 0.5 + dt) - prob.u(x, y, 0.5 - dt)) / (2 * dt)
    assert np.allclose(dudt, 0.0, atol=1e-8)


def test_initial_condition() -> None:
    prob = GaussianHotspot(sigma=0.15, radius=0.2, omega=2 * np.pi)
    x, y = _grid()
    assert np.allclose(prob.u0(x, y), prob.u(x, y, 0.0))
