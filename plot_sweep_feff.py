"""Single-panel superposition heatmap: effective computed features per neuron.

Per cell of the (p, N) sweep we compute, per feature, the fraction of L4
loss the trained network eliminates relative to the best *constant*
predictor of ReLU(x_i) (a pure bias, i.e. zero computation):

    r_i = max(0, 1 - l4_i / l4_const(p)),   l4_const(p) = min_c E[(ReLU(x)-c)^4]

F_eff = sum_i r_i is the effective number of computed features (an L4
analog of summed R^2). The panel shows F_eff / N: any zero-superposition
solution (naive, emulate-bias, constant) scores <= ~1, so F_eff/N > 1
means the network computes more features than it has neurons.

  python plot_sweep_feff.py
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
    ap.add_argument("--out", default="figures/sweep_feff_heatmap.png")
    args = ap.parse_args()
    d = np.load(args.data, allow_pickle=True)

    feff = np.zeros((len(P_LIST), len(N_LIST)))
    for i, p in enumerate(P_LIST):
        base = best_const_l4(p)
        for j, n in enumerate(N_LIST):
            pf = d[f"pf_l4_p{p:g}_N{n}"]  # (seeds, features)
            r = np.clip(1 - pf / base, 0, None)
            feff[i, j] = r.sum(axis=1).mean()

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    im = ax.imshow(feff, cmap="RdBu_r", vmin=feff.min(), vmax=float(F),
                   aspect="auto")
    span = float(F) - feff.min()
    for i in range(feff.shape[0]):
        for j in range(feff.shape[1]):
            v = feff[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=11,
                    color="white" if not 0.25 < (v - feff.min()) / span < 0.75 else "#1a1a1a")
    ax.set_xticks(range(len(N_LIST)))
    ax.set_xticklabels([f"{round(F/n, 1):g}" if abs(F/n - round(F/n, 1)) < 0.04
                        else f"{F/n:.2f}" for n in N_LIST], fontsize=13)
    ax.set_yticks(range(len(P_LIST)))
    ax.set_yticklabels([f"{p * F:g}" for p in P_LIST], fontsize=13)
    ax.set_xlabel("ratio of features to neurons", fontsize=15)
    ax.set_ylabel("expected active features", fontsize=15)
    cb = fig.colorbar(im, ax=ax, shrink=0.9)
    cb.ax.tick_params(labelsize=13)
    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
