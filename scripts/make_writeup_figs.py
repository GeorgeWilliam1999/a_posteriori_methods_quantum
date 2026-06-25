"""Export the key Phase-2 figures (used by the Notion write-ups) into docs/figs/.

Reproduces, as standalone PNGs, the figures embedded in
notebooks/04_a_posteriori_indicators.ipynb:
  - indicator_map.png    : per-element residual indicator eta_{S,K} vs the solution (section A)
  - effectivity.png      : estimator vs true error + bounded/stable effectivity index (section B)
  - quantum_shotconv.png : quantum (sampled) estimate of the REAL eta_S^2 vs shot budget (section D)
  - marking_scramble.png : Doerfler marking accuracy + true vs shot-noisy marks (section E)

Run in env `qafem`:  python scripts/make_writeup_figs.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import Triangulation
from scipy.sparse.linalg import eigsh

from qafem.problem import GaussianHotspot
from qafem.fem.mesh import unit_square_mesh
from qafem.fem.spaces import FunctionSpace
from qafem.fem.assembly import assemble_stiffness
from qafem.timestepping import BackwardEulerHeat
from qafem.solvers.classical import ClassicalSolver
from qafem.estimators.spatial import (
    spatial_indicator_sq,
    global_spatial_forms,
    assemble_global_spatial_sq,
)
from qafem.estimators.forms import quadratic, cross, linear
from qafem.estimators.study import effectivity_study
from qafem.quantum.estimation import quantum_linear, sampled_quadratic

FIGS = Path(__file__).resolve().parent.parent / "docs" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
prob = GaussianHotspot(sigma=0.15, kappa=1.0, radius=0.2, omega=2 * np.pi)


def snapshots(space, T=0.4, num_steps=40):
    snaps = {}
    BackwardEulerHeat(prob, space, solver=ClassicalSolver()).solve(
        T=T, num_steps=num_steps,
        observer=lambda n, t, u: snaps.__setitem__(n, (t, u.copy())))
    return snaps


# ---- A: the local indicator map -------------------------------------------------
space = FunctionSpace.p1(unit_square_mesh(5), intorder=4)
snaps = snapshots(space)
t_n, u_n = snaps[40]
_, u_prev = snaps[39]
dt = 0.4 / 40
eta_K2 = spatial_indicator_sq(space, prob, u_n, u_prev, t_n, dt, kappa=1.0)
eta_K = np.sqrt(eta_K2)

xn, yn = space.doflocs
triang = Triangulation(xn, yn, space.mesh.t.T)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
tc = ax[0].tripcolor(triang, facecolors=eta_K, cmap="viridis")
fig.colorbar(tc, ax=ax[0])
cx, cy = prob.center(t_n)
ax[0].plot(cx, cy, "r+", ms=14, mew=2)
ax[0].set_title(r"local indicator $\eta_{S,K}$ (data residual + flux jump)")
ax[0].set_aspect("equal")
ax[1].tricontourf(triang, u_n, levels=30, cmap="inferno")
ax[1].plot(cx, cy, "c+", ms=14, mew=2)
ax[1].set_title(r"solution $u_h$ (moving Gaussian hot-spot)")
ax[1].set_aspect("equal")
fig.suptitle(r"The indicator lights up at the hot-spot — using only $u_h$ and $f$, never the true error")
fig.tight_layout()
fig.savefig(FIGS / "indicator_map.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print("wrote indicator_map.png; global eta_S =", float(np.sqrt(eta_K2.sum())))


# ---- B: reliability / efficiency ------------------------------------------------
pts = effectivity_study(prob, T=0.5, refinements=[2, 3, 4, 5], n_steps=40)
I = np.array([p.effectivity for p in pts])
hs = [p.h for p in pts]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].loglog(hs, [p.eta_total for p in pts], "o-", label=r"estimator $\eta$")
ax[0].loglog(hs, [p.true_error for p in pts], "s-", label=r"true error $\|u-u_h\|_E$")
ax[0].invert_xaxis()
ax[0].set(xlabel="h", ylabel="energy norm")
ax[0].legend()
ax[0].grid(which="both", ls=":")
ax[1].semilogx(hs, I, "D-", color="C2")
ax[1].axhline(I.mean(), ls="--", alpha=.5, color="k")
ax[1].invert_xaxis()
ax[1].set(xlabel="h", ylabel=r"effectivity $\eta/\|u-u_h\|_E$",
          title=f"bounded & stable: {I.mean():.2f} ± {I.std():.2f}")
ax[1].grid(ls=":")
fig.tight_layout()
fig.savefig(FIGS / "effectivity.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"wrote effectivity.png; effectivity index = {I.mean():.2f} ± {I.std():.2f}")


# ---- D: quantum estimate of the REAL indicator vs shot budget -------------------
sp3 = FunctionSpace.p1(unit_square_mesh(3), intorder=4)
sn = snapshots(sp3)
tn, un = sn[40]
_, up = sn[39]
dtn = 0.4 / 40
f3 = global_spatial_forms(sp3, prob, tn, kappa=1.0)
classical = float(spatial_indicator_sq(sp3, prob, un, up, tn, dtn, 1.0).sum())
# noiseless quantum cross-check (must equal classical to ~1e-15)
from qafem.quantum.estimation import quantum_quadratic, quantum_cross
q_noiseless = assemble_global_spatial_sq(
    f3, un, up, dtn,
    lambda u, B: quantum_quadratic(u, B.toarray()).value,
    lambda a, b, B: quantum_cross(a, b, B.toarray()).value,
    lambda F, u: quantum_linear(F, u).value)
print(f"noiseless quantum eta_S^2 vs classical: |diff| = {abs(q_noiseless - classical):.2e}")

w3 = (un - up) / dtn


def etaS2_sampled(N, seed):
    wMw = sampled_quadratic(w3, f3.M, N, seed=seed).value
    Fw = quantum_linear(f3.F, w3, shots=N, seed=seed + 1).value
    edge = sampled_quadratic(un, f3.G_jump, N, seed=seed + 2).value
    return f3.h2 * (f3.int_f2 - 2 * Fw + wMw) + edge


grid = [int(1e6), int(1e7), int(1e8), int(1e9), int(1e10), int(1e12)]
mean, std = [], []
for N in grid:
    s = [etaS2_sampled(N, 10 * i) for i in range(20)]
    mean.append(np.mean(s))
    std.append(np.std(s))
fig = plt.figure(figsize=(6.8, 4.4))
plt.errorbar(grid, mean, yerr=std, fmt="o-", capsize=3, label=r"quantum (sampled) $\hat\eta_S^2$")
plt.axhline(classical, ls="--", color="k", label=r"classical $\eta_S^2$")
plt.xscale("log")
plt.xlabel(r"shots $N$")
plt.ylabel(r"estimated $\eta_S^2$")
plt.title("Quantum estimate of the REAL indicator vs shot budget")
plt.legend()
plt.grid(ls=":")
fig.tight_layout()
fig.savefig(FIGS / "quantum_shotconv.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"wrote quantum_shotconv.png; classical eta_S^2 = {classical:.4f}")


# ---- E: marking under shot noise ------------------------------------------------
K = assemble_stiffness(space, kappa=1.0)
alpha = float(eigsh(K, k=1, which="LM", return_eigenvectors=False)[0])
unorm2 = float(u_n @ u_n)


def marked_set(values, theta=0.5):
    order = np.argsort(values)[::-1]
    cs = np.cumsum(values[order])
    k = int(np.searchsorted(cs, theta * cs[-1])) + 1
    return set(order[:k].tolist())


true_marks = marked_set(eta_K2, 0.5)
rng = np.random.default_rng(0)
Ns = np.logspace(5, 13, 9)
frac_curve = []
for N in Ns:
    sig = unorm2 * alpha / np.sqrt(N)
    frac_curve.append(np.mean([
        len(marked_set(np.maximum(eta_K2 + rng.normal(0, sig, eta_K2.size), 0)) & true_marks)
        / len(true_marks) for _ in range(20)]))


def mark_field(marks):
    a = np.zeros(eta_K2.size)
    a[list(marks)] = 1.0
    return a


N_show = int(1e9)
sig = unorm2 * alpha / np.sqrt(N_show)
noisy_marks = marked_set(
    np.maximum(eta_K2 + np.random.default_rng(1).normal(0, sig, eta_K2.size), 0))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
ax[0].semilogx(Ns, frac_curve, "o-")
ax[0].axhline(1, ls=":", color="grey")
ax[0].set(xlabel="shots $N$", ylabel="correctly-marked fraction", ylim=(0, 1.05),
          title="Dörfler marking accuracy vs shots")
ax[0].grid(ls=":")
ax[1].tripcolor(triang, facecolors=mark_field(true_marks), cmap="Reds", vmin=0, vmax=1)
ax[1].set_title(f"true marks ({len(true_marks)} elems)")
ax[1].set_aspect("equal")
ax[2].tripcolor(triang, facecolors=mark_field(noisy_marks), cmap="Reds", vmin=0, vmax=1)
ax[2].set_title(f"shot-noisy marks, N={N_show:.0e} ({len(noisy_marks)} elems)")
ax[2].set_aspect("equal")
fig.tight_layout()
fig.savefig(FIGS / "marking_scramble.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"wrote marking_scramble.png; true marks = {len(true_marks)}, noisy(1e9) = {len(noisy_marks)}")
print("all figures written to", FIGS)
