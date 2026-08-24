"""Loss versus number of simultaneously active features (reviewer request).

For k = 1..K_MAX, sample inputs with exactly k active features (values
uniform on (-1, 1)) and measure the mean per-output L4 loss of the
L4-trained networks (10 seeds) and, for reference, the L2-trained naive
networks. The do-nothing baseline at exactly k active is k/(10 F) per
output. At the training sparsity p = 0.02 the expected number of active
features is 2.

  python interference_curve.py
"""
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

F, N = 100, 50
K_LIST = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
BATCH = 100_000
CKPT_L4 = "weights/seedexp_100f_50n_L4_10seeds_100000steps.pt"
CKPT_L2 = "weights/seedexp_100f_50n_L2_10seeds_100000steps.pt"
OUT = Path("figures/interference.png")


def batch_k_active(k, gen):
    idx = torch.rand(BATCH, F, generator=gen).argsort(dim=1)[:, :k]
    vals = torch.rand(BATCH, k, generator=gen) * 2 - 1
    x = torch.zeros(BATCH, F)
    x.scatter_(1, idx, vals)
    return x, torch.relu(x)


def curve(W_in, W_out, gen):
    losses = []
    for k in K_LIST:
        x, y = batch_k_active(k, gen)
        per_seed = []
        for s in range(W_in.shape[0]):
            err = torch.relu(x @ W_in[s].T) @ W_out[s].T - y
            per_seed.append(float((err.abs() ** 4).mean()))
        losses.append(per_seed)
    return np.array(losses)  # (len(K_LIST), S)


def main():
    gen = torch.Generator().manual_seed(1234)
    l4 = torch.load(CKPT_L4, map_location="cpu", weights_only=False)
    l2 = torch.load(CKPT_L2, map_location="cpu", weights_only=False)
    c4 = curve(l4["W_in"], l4["W_out"], gen)
    c2 = curve(l2["W_in"], l2["W_out"], gen)
    dn = np.array([k / (10 * F) for k in K_LIST])

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for c, color, label in [(c4, "tab:blue", "$L^4$-trained"),
                            (c2, "tab:red", "$L^2$-trained (naive)")]:
        m = c.mean(axis=1)
        ax.plot(K_LIST, m, "o-", color=color, label=label, ms=4)
        ax.fill_between(K_LIST, c.min(axis=1), c.max(axis=1),
                        color=color, alpha=0.2, lw=0)
    ax.plot(K_LIST, dn, "k--", lw=1, label="do-nothing")
    ax.axvline(2, color="gray", lw=0.8, ls=":")
    ax.text(2.1, 0.93, "$pF=2$", fontsize=8, color="gray",
            transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(K_LIST)
    ax.set_xticklabels([str(k) for k in K_LIST], fontsize=8)
    ax.minorticks_off()
    ax.set_xlabel("number of simultaneously active features $k$")
    ax.set_ylabel("mean per-output $L^4$ loss")
    ax.legend(fontsize=8)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=140)
    print(f"saved -> {OUT}")
    for i, k in enumerate(K_LIST):
        print(f"k={k:3d}  L4-trained {c4[i].mean():.3e}  "
              f"naive {c2[i].mean():.3e}  do-nothing {dn[i]:.3e}")


if __name__ == "__main__":
    main()
