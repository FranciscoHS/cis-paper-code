"""Null condition for the codeword swap test (reviewer request).

Real test (swap_test.py): feature i's hidden values placed on feature j's
codeword neurons decode to j. Null condition here: the same values placed on
a uniformly random subset of neurons of the same size K. If the codeword
positions carry the identity, the null rate for "decodes to j" should be
near chance and far below the real test's rate.

  python swap_null.py [weights/seedexp_100f_50n_L4_10seeds_100000steps.pt]
"""
import argparse
from collections import defaultdict

import numpy as np
import torch

from swap_test import swap_test


def null_test(W_in, W_out, n_null=20, seed=0):
    N, F = W_in.shape
    g = torch.Generator().manual_seed(seed)
    active_pos = []
    for j in range(F):
        h = torch.relu(W_in[:, j])
        active_pos.append(torch.where(h > 0)[0])

    groups = defaultdict(list)
    for i, p in enumerate(active_pos):
        groups[len(p)].append(i)

    n_trials = hit_j = hit_i = 0
    for k, members in groups.items():
        if len(members) < 2:
            continue
        for i in members:
            vals = torch.relu(W_in[:, i])[active_pos[i]]
            for j in members:
                if j == i:
                    continue
                for _ in range(n_null):
                    pos = torch.randperm(N, generator=g)[:k].sort().values
                    h = torch.zeros(N)
                    h[pos] = vals
                    top = int((W_out @ h).argmax())
                    n_trials += 1
                    hit_j += top == j
                    hit_i += top == i
    return {"n_trials": n_trials, "frac_j": hit_j / n_trials,
            "frac_i": hit_i / n_trials}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weights", nargs="?",
                    default="weights/seedexp_100f_50n_L4_10seeds_100000steps.pt")
    ap.add_argument("--n-null", type=int, default=5)
    args = ap.parse_args()
    sd = torch.load(args.weights, map_location="cpu", weights_only=False)
    W_in, W_out = sd["W_in"], sd["W_out"]
    if W_in.dim() == 2:
        W_in, W_out = W_in.unsqueeze(0), W_out.unsqueeze(0)

    real_j, null_j, pairs = [], [], []
    for s in range(W_in.shape[0]):
        r = swap_test(W_in[s], W_out[s])
        nl = null_test(W_in[s], W_out[s], n_null=args.n_null, seed=s)
        real_j.append(r["frac_argmax_j"])
        null_j.append(nl["frac_j"])
        pairs.append(r["n_pairs"])
        print(f"seed {s}: real frac_j={r['frac_argmax_j']:.4f} "
              f"({r['n_pairs']} pairs)  null frac_j={nl['frac_j']:.4f} "
              f"({nl['n_trials']} trials)", flush=True)

    print(f"\nreal:  mean {np.mean(real_j):.4f}  min {np.min(real_j):.4f}")
    print(f"null:  mean {np.mean(null_j):.4f}  max {np.max(null_j):.4f}")
    print(f"pairs per seed: min {min(pairs)}  max {max(pairs)}")


if __name__ == "__main__":
    main()
