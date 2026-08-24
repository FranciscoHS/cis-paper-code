"""Phase-diagram heatmaps for the sparsity x width sweep (Fig: sweep).

Two panels over the (p, N) grid of sweep_sparsity_ratio.npz:
  left  -- advantage: mean per-feature L4 of the best non-superposition
           baseline (naive / emulate-bias / do-nothing) divided by the
           trained network's, log color scale (>1 = trained wins);
  right -- evenness: CV of the trained per-feature L4 across features
           (mean over seeds). Low = even superposition-like error.

  python plot_sweep_heatmap.py
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import argparse

P_LIST = [0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.16, 0.24, 0.32, 0.48, 0.64, 0.96]
N_LIST = [80, 66, 50, 40, 33, 25, 20]
F = 100


def annotate(ax, grid, fmt):
    lo, hi = np.log(grid.min()), np.log(grid.max())
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            frac = (np.log(grid[i, j]) - lo) / (hi - lo)
            ax.text(j, i, fmt(grid[i, j]), ha="center", va="center",
                    fontsize=8, color="white" if frac > 0.55 else "#1a1a1a")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/sweep_sparsity_ratio.npz")
    ap.add_argument("--out", default="figures/sweep_heatmap.png")
    args = ap.parse_args()
    d = np.load(args.data, allow_pickle=True)

    ratio = np.zeros((len(P_LIST), len(N_LIST)))
    cv = np.zeros_like(ratio)
    for i, p in enumerate(P_LIST):
        for j, n in enumerate(N_LIST):
            pf = d[f"pf_l4_p{p:g}_N{n}"]
            naive = (1 - n / F) * p / 10
            best = min(naive, d[f"bias_l4_p{p:g}_N{n}"].mean(), p / 10)
            ratio[i, j] = best / pf.mean()
            cv[i, j] = (pf.std(axis=1) / pf.mean(axis=1)).mean()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    panels = [
        (ratio, "Blues", "best baseline / trained (per-feature $L^4$)",
         lambda v: f"{v:.0f}x" if v >= 10 else f"{v:.1f}x"),
        (cv, "Reds", "CV of per-feature $L^4$ across features",
         lambda v: f"{v:.2f}"),
    ]
    for ax, (grid, cmap, title, fmt) in zip(axes, panels):
        im = ax.imshow(grid, cmap=cmap, norm=LogNorm(), aspect="auto")
        annotate(ax, grid, fmt)
        ax.set_xticks(range(len(N_LIST)))
        ax.set_xticklabels([f"{n}\n{F / n:.2g}" for n in N_LIST], fontsize=8)
        ax.set_yticks(range(len(P_LIST)))
        ax.set_yticklabels([f"{p:g}\n{p * F:g}" for p in P_LIST], fontsize=8)
        ax.set_xlabel("neurons $N$  /  compression $F/N$")
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.9)
    axes[0].set_ylabel("sparsity $p$  /  expected active $pF$")
    fig.suptitle(f"$L^4$-trained axis-aligned model, $F={F}$ features, "
                 "5 seeds per cell", fontsize=10)
    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out, dpi=140)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
