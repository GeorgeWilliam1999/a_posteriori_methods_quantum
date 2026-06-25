"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from qafem.problem import GaussianHotspot


@pytest.fixture
def moving_problem() -> GaussianHotspot:
    """A genuinely time-dependent manufactured solution (moving centre)."""
    return GaussianHotspot(sigma=0.15, kappa=1.3, radius=0.2, omega=2 * np.pi)
