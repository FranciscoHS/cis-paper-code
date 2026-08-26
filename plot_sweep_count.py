"""Thresholded-count heatmap: features computed per cell of the (p, N) sweep.

A feature counts as computed when the trained network's per-feature L4 loss
beats the reference by at least MARGIN (default 10%), i.e. r_i > MARGIN.
The reference is the strongest of: the best constant (analytic), the best
width-realizable (rank floor(N/2), bias-free) linear map (--ref), and the
affine part of the trained network's own function (--surrogate, per seed and
feature) -- a feature whose performance is attributable to an affine map is
no evidence of non-linear computation.

Cells are annotated with the count (out of F=100) and colored by count / N on
a log2 scale: white for count <= N (no superposition), increasingly blue for
count > N (more computed features than neurons).

  python plot_sweep_count.py --margin 0.1
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

import argparse

P_LIST = [0.005, 0.02, 0.08, 0.12, 0.16, 0.24, 0.32, 0.48, 0.64, 0.96, 1.0]
N_LIST = [200, 100, 80, 66, 50, 40, 33, 25, 20]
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
    ap.add_argument("--ref", default=None,
                    help="path to data/linear_ref.json (best width-realizable "
                         "linear map per cell); folded into the reference "
                         "when given")
    ap.add_argument("--surrogate", default=None,
                    help="path to data/affine_surrogate.npz (per-seed "
                         "per-feature task loss of each trained network's "
                         "own affinization); folded into the reference "
                         "when given")
    ap.add_argument("--out", default="figures/sweep_count.png")
    args = ap.parse_args()
    d = np.load(args.data, allow_pickle=True)
    lin = None
    if args.ref:
        import json
        lin = json.load(open(args.ref))
    sur = np.load(args.surrogate, allow_pickle=True) if args.surrogate else None

    count = np.zeros((len(P_LIST), len(N_LIST)))
    for i, p in enumerate(P_LIST):
        base_c = best_const_l4(p)
        for j, n in enumerate(N_LIST):
            tag = f"p{p:g}_N{n}"
            base = base_c
            if lin is not None:
                base = min(base_c, lin[tag]["mean"])
            pf = d[f"pf_l4_{tag}"]  # (seeds, features)
            ref = np.full_like(pf, base)
            if sur is not None:
                ref = np.minimum(ref, sur[f"sur_l4_{tag}"])
            r = 1 - pf / ref
            count[i, j] = (r > args.margin).sum(axis=1).mean()

    n_arr = np.array(N_LIST, dtype=float)
    # log2(count / N), clipped: everything at or below the C = N boundary is
    # white; blue depth measures how far the count exceeds the neuron count.
    ratio = count / n_arr[None, :]
    vmax = np.log2(F / n_arr.min())
    color = np.clip(np.log2(np.maximum(ratio, 1e-6)), 0, vmax)

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    im = ax.imshow(color, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
    for i in range(count.shape[0]):
        for j in range(count.shape[1]):
            ax.text(j, i, f"{count[i, j]:.0f}", ha="center", va="center",
                    fontsize=10,
                    color="white" if color[i, j] > 0.6 * vmax else "#1a1a1a")
    ax.set_xticks(range(len(N_LIST)))
    ax.set_xticklabels([f"{n}" for n in N_LIST], fontsize=13)
    ax.set_yticks(range(len(P_LIST)))
    ax.set_yticklabels([f"{p:g}" for p in P_LIST], fontsize=13)
    ax.set_xlabel("number of neurons", fontsize=15)
    ax.set_ylabel("probability of feature active", fontsize=15)
    draw_no_superposition_outline(ax, count <= n_arr[None, :])
    cb = fig.colorbar(im, ax=ax, shrink=0.9)
    tick_ratios = [1, 1.5, 2, 3, 5]
    cb.set_ticks([np.log2(t) for t in tick_ratios])
    cb.set_ticklabels([f"{t:g}" for t in tick_ratios])
    cb.set_label(r"computed features per neuron  $C/N$", fontsize=12)
    cb.ax.tick_params(labelsize=11)
    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
