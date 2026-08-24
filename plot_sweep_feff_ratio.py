"""Superposition-preference heatmap: F_eff / N per cell of the (p, N) sweep.

Same data as plot_sweep_feff.py (Fig 8), but each cell shows the ratio of the
effective number of computed features to the neuron count N -- i.e. to what
the best naive-like (zero-superposition) solution achieves, since the naive
and emulate-bias baselines both score exactly N. The diverging colormap is
centered at 1 and log-scaled symmetrically, so equal relative deficits and
excesses are equally saturated: blue cells prefer a superposition-like
solution (F_eff > N), red cells fall short of the naive score, white means
no preference.

  python plot_sweep_feff_ratio.py
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.optimize import minimize_scalar

import argparse

P_LIST = [0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.16, 0.24, 0.32, 0.48, 0.64, 0.96]
N_LIST = [80, 66, 50, 40, 33, 25, 20]
F = 100


def best_const_l4(p):
    """Min over c of E[(ReLU(x)-c)^4], x zero w.p. 1-p, else U(-1,1)."""
    def f(c):
        return (1 - p / 2) * c**4 + (p / 2) * ((1 - c)**5 + c**5) / 5
    return minimize_scalar(f, bounds=(0, 1), method="bounded").fun


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/sweep_sparsity_ratio.npz")
    ap.add_argument("--out", default="figures/sweep_feff_ratio.png")
    args = ap.parse_args()
    d = np.load(args.data, allow_pickle=True)

    ratio = np.zeros((len(P_LIST), len(N_LIST)))
    for i, p in enumerate(P_LIST):
        base = best_const_l4(p)
        for j, n in enumerate(N_LIST):
            pf = d[f"pf_l4_p{p:g}_N{n}"]  # (seeds, features)
            r = np.clip(1 - pf / base, 0, None)
            ratio[i, j] = r.sum(axis=1).mean() / n

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    logr = np.log2(ratio)
    m = np.abs(logr).max()
    im = ax.imshow(logr, cmap="RdBu", vmin=-m, vmax=m, aspect="auto")
    for i in range(ratio.shape[0]):
        for j in range(ratio.shape[1]):
            v = ratio[i, j]
            ax.text(j, i, f"{v:.2f}" if v < 2 else f"{v:.1f}",
                    ha="center", va="center", fontsize=10,
                    color="white" if abs(logr[i, j]) > 0.6 * m else "#1a1a1a")
    ax.set_xticks(range(len(N_LIST)))
    ax.set_xticklabels([f"{round(F/n, 1):g}" if abs(F/n - round(F/n, 1)) < 0.04
                        else f"{F/n:.2f}" for n in N_LIST], fontsize=13)
    ax.set_yticks(range(len(P_LIST)))
    ax.set_yticklabels([f"{p * F:g}" for p in P_LIST], fontsize=13)
    ax.set_xlabel("ratio of features to neurons", fontsize=15)
    ax.set_ylabel("expected active features", fontsize=15)
    cb = fig.colorbar(im, ax=ax, shrink=0.9)
    tick_ratios = [r for r in [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]
                   if -m <= np.log2(r) <= m]
    cb.set_ticks([np.log2(r) for r in tick_ratios])
    cb.set_ticklabels([f"{r:g}" for r in tick_ratios])
    cb.set_label(r"$F_{\rm eff}\,/\,N$   (>1: superposition beats naive)",
                 fontsize=12)
    cb.ax.tick_params(labelsize=11)
    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
