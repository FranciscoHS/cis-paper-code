"""Thresholded-count heatmap: features computed (beating best-constant by a
margin) per cell of the (p, N) sweep.

Alternative to the partial-credit F_eff of plot_sweep_feff_ratio.py: a feature
counts as computed when its per-feature L4 loss beats the best constant
predictor by at least MARGIN (default 10%), i.e. r_i > MARGIN. The count is
metric- and threshold-robust in the sparse regime (see paper discussion), and
separates "how many features are computed" from "how well".

Cells are annotated with the count (out of F=100) and colored by count / N on
the same symmetric log2 diverging scale as the F_eff ratio plot: blue = more
computed features than neurons (superposition), red = fewer.

  python plot_sweep_count.py --margin 0.1
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

import argparse

P_LIST = [0.005, 0.02, 0.08, 0.24, 0.32, 0.48, 0.64, 0.96]
N_LIST = [80, 66, 50, 40, 33, 25, 20]
F = 100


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
    ap.add_argument("--data", default="data/sweep_sparsity_ratio.npz")
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--linear-ref", default=None,
                    help="path to data/linear_ref.json; if given, the "
                         "reference is the stronger of the best constant and "
                         "the best rank-floor(N/2) linear map per cell")
    ap.add_argument("--out", default="figures/sweep_count.png")
    args = ap.parse_args()
    d = np.load(args.data, allow_pickle=True)
    lin = None
    if args.linear_ref:
        import json
        lin = json.load(open(args.linear_ref))

    count = np.zeros((len(P_LIST), len(N_LIST)))
    for i, p in enumerate(P_LIST):
        base_c = best_const_l4(p)
        for j, n in enumerate(N_LIST):
            base = base_c
            if lin is not None:
                base = min(base_c, lin[f"p{p:g}_N{n}"]["mean"])
            pf = d[f"pf_l4_p{p:g}_N{n}"]  # (seeds, features)
            r = 1 - pf / base
            count[i, j] = (r > args.margin).sum(axis=1).mean()

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    im = ax.imshow(count, cmap="RdBu", vmin=0, vmax=100, aspect="auto")
    for i in range(count.shape[0]):
        for j in range(count.shape[1]):
            ax.text(j, i, f"{count[i, j]:.0f}", ha="center", va="center",
                    fontsize=10,
                    color="white" if abs(count[i, j] - 50) > 30 else "#1a1a1a")
    ax.set_xticks(range(len(N_LIST)))
    ax.set_xticklabels([f"{round(F/n, 1):g}" if abs(F/n - round(F/n, 1)) < 0.04
                        else f"{F/n:.2f}" for n in N_LIST], fontsize=13)
    ax.set_yticks(range(len(P_LIST)))
    ax.set_yticklabels([f"{p * F:g}" for p in P_LIST], fontsize=13)
    ax.set_xlabel("ratio of features to neurons", fontsize=15)
    ax.set_ylabel("expected active features", fontsize=15)
    draw_no_superposition_outline(ax, count <= np.array(N_LIST)[None, :])
    cb = fig.colorbar(im, ax=ax, shrink=0.9)
    cb.set_ticks([0, 25, 50, 75, 100])
    ref = "vs linear ref, " if lin is not None else ""
    cb.set_label(rf"computed features  ({ref}margin {args.margin:g})",
                 fontsize=12)
    cb.ax.tick_params(labelsize=11)
    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
