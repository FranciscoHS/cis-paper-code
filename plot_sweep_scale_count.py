"""Thresholded-count heatmap over the fixed-ratio scale sweep (F/N = 2).

Same criterion as plot_sweep_count.py -- a feature counts as computed when its
per-feature L4 loss beats the best constant predictor by at least MARGIN --
over the sweep_scale_r2.py grid, where the feature-to-neuron ratio is held at
2 and the scale N varies (F = 2N). Cells are annotated with the raw count
(out of F = 2N) and colored by the percentage of features computed on a fixed
0-100% scale shared with plot_sweep_count.py (where F = 100 throughout, so
count and percentage coincide). At ratio 2, 50% is exactly the naive score.

  python plot_sweep_scale_count.py --margin 0.1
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
    def f(c):
        return (1 - p / 2) * c**4 + (p / 2) * ((1 - c)**5 + c**5) / 5
    return minimize_scalar(f, bounds=(0, 1), method="bounded").fun




def draw_no_superposition_outline(ax, mask, label="count $\\leq N$"):
    """Outline the region of cells where mask is True (no superposition)."""
    rows, cols = mask.shape
    first = True
    for i in range(rows):
        for j in range(cols):
            if not mask[i, j]:
                continue
            segs = []
            if i == 0 or not mask[i - 1, j]:
                segs.append(([j - .5, j + .5], [i - .5, i - .5]))
            if i == rows - 1 or not mask[i + 1, j]:
                segs.append(([j - .5, j + .5], [i + .5, i + .5]))
            if j == 0 or not mask[i, j - 1]:
                segs.append(([j - .5, j - .5], [i - .5, i + .5]))
            if j == cols - 1 or not mask[i, j + 1]:
                segs.append(([j + .5, j + .5], [i - .5, i + .5]))
            for x, y in segs:
                ax.plot(x, y, color="#1a1a1a", lw=2.5,
                        label=label if first else None,
                        solid_capstyle="projecting")
                first = False
    if not first:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=10,
                  framealpha=0.9)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/sweep_scale_r2.npz")
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--out", default="figures/sweep_scale_count.png")
    args = ap.parse_args()
    d = np.load(args.data, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    n_list, k_list, R = meta["n_list"], meta["k_list"], meta["ratio"]

    count = np.full((len(k_list), len(n_list)), np.nan)
    pct = np.full_like(count, np.nan)
    for i, k in enumerate(k_list):
        for j, n in enumerate(n_list):
            tag = f"k{k:g}_N{n}"
            if f"pf_l4_{tag}" not in d.files:
                continue
            f = R * n
            base = best_const_l4(k / f)
            r = 1 - d[f"pf_l4_{tag}"] / base
            count[i, j] = (r > args.margin).sum(axis=1).mean()
            pct[i, j] = 100 * count[i, j] / f

    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(pct, cmap="RdBu", vmin=0, vmax=100, aspect="auto")
    for i in range(count.shape[0]):
        for j in range(count.shape[1]):
            if np.isnan(count[i, j]):
                ax.text(j, i, "--", ha="center", va="center",
                        fontsize=10, color="#999999")
                continue
            ax.text(j, i, f"{count[i, j]:.0f}", ha="center", va="center",
                    fontsize=10,
                    color="white" if abs(pct[i, j] - 50) > 30 else "#1a1a1a")
    ax.set_xticks(range(len(n_list)))
    ax.set_xticklabels([f"{n}" for n in n_list], fontsize=13)
    ax.set_yticks(range(len(k_list)))
    ax.set_yticklabels([f"{k:g}" for k in k_list], fontsize=13)
    ax.set_xlabel(f"neurons $N$   (features $F = {R}N$)", fontsize=15)
    ax.set_ylabel("expected active features", fontsize=15)
    draw_no_superposition_outline(
        ax, np.nan_to_num(count, nan=np.inf) <= np.array(n_list)[None, :])
    cb = fig.colorbar(im, ax=ax, shrink=0.9)
    cb.set_ticks([0, 25, 50, 75, 100])
    cb.set_label(rf"% of features computed  (margin {args.margin:g})",
                 fontsize=12)
    cb.ax.tick_params(labelsize=11)
    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
