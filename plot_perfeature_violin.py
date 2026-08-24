"""Alternative to the sorted-scatter per-feature loss figure (Fig 2): a violin
plot of the per-feature MSE distribution at each loss exponent.

Shows the same point --- L2 spreads error unevenly (bimodal: half the features
near 0, half near 1/3), the higher exponents concentrate it --- but as a
distribution per exponent rather than a sorted curve. For comparison with the
current scatter so we can pick whichever reads better (feedback item A4).

  python plot_perfeature_violin.py
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 14, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13})

import argparse

EXPS = ["2", "2.5", "3", "4", "6", "8"]


def _get_exp(d, e, prefix="exp"):
    """Look up an exponent's array, tolerating 'exp_2' vs 'exp_2.0' key styles."""
    for k in (f"{prefix}_{e}", f"{prefix}_{float(e)}",
              f"{prefix}_{int(float(e))}"):
        if k in d.files:
            return d[k]
    raise KeyError(f"exponent {e} not in {d.files}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=None)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--exps", nargs="+", default=EXPS,
                    help="loss exponents to plot (default: all of Fig 2's)")
    ap.add_argument("--dist", choices=["xpos", "all"], default="xpos",
                    help="xpos: per-feature MSE conditioned on the feature "
                         "being active with x>0 (original). all: unconditional "
                         "MSE over the full training distribution.")
    args = ap.parse_args()
    if args.dist == "all":
        # per-feature L4 (the training objective), unconditional over the
        # full training distribution
        args.data = args.data or "data/seed_experiments_alldist.npz"
        args.baseline = args.baseline or args.data
        args.out = args.out or "figures/per_feature_violin_alldist.png"
        # do-nothing: E[relu(x)^4] = p * E[relu(U(-1,1))^4] = 0.02/10
        base_val, base_label = 0.02 / 10, "do-nothing baseline (1/500)"
        ylabel = r"per-feature $L^4$ loss"
        prefix, bias_key = "expl4", "pf_bias_l4"
    else:
        args.data = args.data or "data/seed_experiments.npz"
        args.baseline = args.baseline or "data/feedback_experiments.npz"
        args.out = args.out or "figures/per_feature_violin.png"
        base_val, base_label = 1 / 3, "do-nothing baseline (1/3)"
        ylabel = r"per-feature MSE on $x>0$ samples"
        prefix, bias_key = "exp", "pf_bias"

    d = np.load(args.data, allow_pickle=True)
    # leftmost: the strongest non-superposition baseline (emulate-bias),
    # then the per-feature MSE pooled over seeds for each training exponent
    b = np.load(args.baseline, allow_pickle=True)
    data = [b[bias_key].reshape(-1)]
    labels = ["emulate-\nbias"]
    colors = ["#de2d26"]                       # baseline: mid red
    for e in args.exps:
        data.append(_get_exp(d, e, prefix).reshape(-1))  # (seeds*features,)
        labels.append(f"$L^{{{e}}}$")
        colors.append("#a50f15" if e == "2" else "#08519c")  # L2 naive red, rest blue

    pos = range(1, len(data) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    parts = ax.violinplot(data, showextrema=False, widths=0.85)
    for pc, c in zip(parts["bodies"], colors):
        pc.set_facecolor(c)
        pc.set_alpha(0.6)
    # medians
    meds = [np.median(x) for x in data]
    ax.scatter(pos, meds, color="k", s=14, zorder=3, label="median")

    ax.axhline(base_val, color="#fb6a4a", lw=1.4, ls=(0, (6, 4)),
               label=base_label)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels)
    ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right", fontsize=13)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out = Path(args.out)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
