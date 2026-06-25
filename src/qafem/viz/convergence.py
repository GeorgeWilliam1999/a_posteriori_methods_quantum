"""Log-log convergence plots.

Phase 1 produces the baseline figure (uniform refinement, observed vs theoretical rate).  Phase 3
overlays adaptive-vs-uniform curves (cf. paper Fig. 11) and Phase 4 overlays the quantum-estimator
points on top.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass
class ConvergenceSeries:
    """One curve on a log-log convergence plot."""

    x: Sequence[float]  # mesh size h, time step dt, or #DoFs
    y: Sequence[float]  # error
    label: str
    marker: str = "o"


def observed_rate(x: Sequence[float], y: Sequence[float]) -> float:
    """Least-squares slope of log(y) vs log(x) -- the empirical convergence order."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    slope, _ = np.polyfit(lx, ly, 1)
    return float(slope)


def plot_convergence(
    series: Sequence[ConvergenceSeries],
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    reference_orders: Sequence[float] = (1.0,),
    path: Path | str | None = None,
) -> "Path | None":
    """Draw log-log curves with dashed reference-order triangles; save if ``path`` given."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    for s in series:
        ax.loglog(s.x, s.y, marker=s.marker, label=f"{s.label} (rate {observed_rate(s.x, s.y):.2f})")

    # reference-order guide lines, anchored to the smallest-x data point so they overlay the data
    if series:
        x0 = np.asarray(series[0].x, float)
        y0 = np.asarray(series[0].y, float)
        anchor = int(np.argmin(x0))
        xa, ya = x0[anchor], y0[anchor]
        xr = np.array([x0.min(), x0.max()])
        for p in reference_orders:
            yr = ya * (xr / xa) ** p
            ax.loglog(xr, yr, "k--", alpha=0.5, lw=1, label=f"O(x^{p:g})")

    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path
    return None
