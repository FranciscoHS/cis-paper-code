"""Superposition-preference heatmap at fixed ratio F/N = 2: F_eff / N vs scale.

Companion plot to plot_sweep_feff_ratio.py, over the sweep_scale_r2.py grid:
the feature-to-neuron ratio is held at the main text's F/N = 2 and the model
scale N varies (F = 2N), so F_eff / N is directly comparable across columns.
A naive-like solution scores exactly 1 on this scale and full superposition
scores 2, at every scale. Symmetric log2 colormap centered at 1, saturating
at 2 (full superposition, blue) and 1/2 (red).

  python plot_sweep_scale_r2.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar


def best_const_l4(p):
    """Min over c of E[(ReLU(x)-c)^4], x zero w.p. 1-p, else U(-1,1)."""
    def f(c):
        return (1 - p / 2) * c**4 + (p / 2) * ((1 - c)**5 + c**5) / 5
    return minimize_scalar(f, bounds=(0, 1), method="bounded").fun


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/sweep_scale_r2.npz")
    ap.add_argument("--out", default="figures/sweep_scale_r2.png")
    args = ap.parse_args()
    d = np.load(args.data, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    n_list, k_list, R = meta["n_list"], meta["k_list"], meta["ratio"]

    ratio = np.full((len(k_list), len(n_list)), np.nan)
    for i, k in enumerate(k_list):
        for j, n in enumerate(n_list):
            tag = f"k{k:g}_N{n}"
            if f"pf_l4_{tag}" not in d.files:
                continue
            f = R * n
            base = best_const_l4(k / f)
            pf = d[f"pf_l4_{tag}"]  # (seeds, features)
            r = np.clip(1 - pf / base, 0, None)
            ratio[i, j] = r.sum(axis=1).mean() / n

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    logr = np.log2(ratio)
    m = 1.0                              # saturate at ratio 2 and 1/2
    im = ax.imshow(logr, cmap="RdBu", vmin=-m, vmax=m, aspect="auto")
    for i in range(ratio.shape[0]):
        for j in range(ratio.shape[1]):
            v = ratio[i, j]
            if np.isnan(v):
                ax.text(j, i, "--", ha="center", va="center",
                        fontsize=10, color="#999999")
                continue
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if abs(logr[i, j]) > 0.6 * m else "#1a1a1a")
    ax.set_xticks(range(len(n_list)))
    ax.set_xticklabels([f"{n}" for n in n_list], fontsize=13)
    ax.set_yticks(range(len(k_list)))
    ax.set_yticklabels([f"{k:g}" for k in k_list], fontsize=13)
    ax.set_xlabel(f"neurons $N$   (features $F = {R}N$)", fontsize=15)
    ax.set_ylabel("expected active features", fontsize=15)
    cb = fig.colorbar(im, ax=ax, shrink=0.9)
    tick_ratios = [0.5, 0.75, 1, 1.5, 2]
    cb.set_ticks([np.log2(r) for r in tick_ratios])
    cb.set_ticklabels([f"{r:g}" for r in tick_ratios])
    cb.set_label(r"$F_{\rm eff}\,/\,N$   (1: naive score, 2: full superposition)",
                 fontsize=11)
    cb.ax.tick_params(labelsize=11)
    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
