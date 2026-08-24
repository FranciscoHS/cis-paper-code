"""Scale sweep at fixed feature-to-neuron ratio F/N = 2.

Companion to sweep_sparsity_ratio.py: instead of varying the ratio at fixed
F=100, hold the ratio at the main text's F/N = 2 and vary the model scale N
(with F = 2N), sweeping the expected number of active features k = pF. With
the ratio fixed, F_eff / N is directly comparable across columns: a naive
solution scores exactly N (ratio 1) and full superposition scores 2N
(ratio 2) at every scale.

Cells with k/F > 0.96 (p near or above 1) are skipped.

Output npz keys, per cell (tags k{k:g}_N{n}):
    pf_l4_{tag}    -> [S, F]  per-feature L4, unconditional
    pf_mse_{tag}   -> [S, F]  per-feature MSE, unconditional
    bias_l4_{tag}  -> [F]     emulate-bias baseline, per-feature L4
    bias_ac_{tag}  -> [2]     fitted (a, c) of the emulate-bias baseline

  python sweep_scale_r2.py                 # full grid, 1 seed per cell
  python sweep_scale_r2.py --seeds 5       # more seeds later
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_seed_experiments import (BATCH, DEVICE, LR, MASTER_SEED, STEPS,
                                  make_eval_set, per_feature_mse, train_seeds)
from sweep_sparsity_ratio import emulate_bias_fit

LOSS_EXP = 4.0
RATIO = 2
N_LIST = [12, 25, 50, 100, 200]
K_LIST = [0.5, 1, 2, 4, 8, 16, 32]      # expected active features pF


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-list", type=int, nargs="+", default=N_LIST)
    ap.add_argument("--k-list", type=float, nargs="+", default=K_LIST)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--out", default="data/sweep_scale_r2.npz")
    ap.add_argument("--weights-dir", default="weights/sweep_scale")
    args = ap.parse_args()
    print(f"device: {DEVICE}")

    wdir = Path(args.weights_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(exist_ok=True)
    results = {}
    if out_path.exists():
        prev = np.load(out_path, allow_pickle=True)
        results = {k: prev[k] for k in prev.files if k != "meta"}
        print(f"resuming: {len(results)} arrays already in {out_path}")

    cells = [(k, n) for k in args.k_list for n in args.n_list
             if k / (RATIO * n) <= 0.96]
    for cell, (k, n) in enumerate(cells, 1):
        f = RATIO * n
        p = k / f
        tag = f"k{k:g}_N{n}"
        wpath = wdir / (f"scale_F{f}_N{n}_k{k:g}_L{LOSS_EXP:g}_"
                        f"{args.seeds}seeds_{args.steps}steps.pt")
        print(f"=== [{cell}/{len(cells)}] {tag} (F={f}, p={p:g}) ===",
              flush=True)
        eval_set = make_eval_set(DEVICE, f=f, p=p)
        if wpath.exists():
            sd = torch.load(wpath, map_location=DEVICE, weights_only=False)
            W_in, W_out = sd["W_in"].to(DEVICE), sd["W_out"].to(DEVICE)
            print("  loaded existing checkpoint", flush=True)
        else:
            W_in, W_out, _ = train_seeds(LOSS_EXP, args.seeds, args.steps,
                                         DEVICE, f=f, n=n, p=p)
            torch.save({"W_in": W_in.cpu(), "W_out": W_out.cpu(),
                        "F": f, "N": n, "p": p, "loss_exp": LOSS_EXP,
                        "seeds": args.seeds, "steps": args.steps,
                        "master_seed": MASTER_SEED, "d_embed": 0},
                       wpath)
        for name, power in [("l4", 4), ("mse", 2)]:
            results[f"pf_{name}_{tag}"] = per_feature_mse(
                W_in, W_out, eval_set, condition="all", power=power, f=f)
        if f"bias_l4_{tag}" not in results:
            pf_b, ac = emulate_bias_fit(f, n, p, eval_set, DEVICE)
            results[f"bias_l4_{tag}"] = pf_b
            results[f"bias_ac_{tag}"] = np.array(ac)
        l4 = results[f"pf_l4_{tag}"]
        cv = (l4.std(axis=1) / l4.mean(axis=1)).mean()
        print(f"  L4 mean={l4.mean():.3e}  CV={cv:.3f}  "
              f"bias {results[f'bias_l4_{tag}'].mean():.3e}", flush=True)
        meta = dict(ratio=RATIO, loss_exp=LOSS_EXP, seeds=args.seeds,
                    steps=args.steps, lr=LR, batch=BATCH,
                    master_seed=MASTER_SEED, k_list=args.k_list,
                    n_list=args.n_list,
                    note="axis-aligned, F = 2N per cell; per-feature metrics "
                         "on the full training distribution; emulate-bias "
                         "fitted per cell under L4")
        np.savez(out_path, meta=json.dumps(meta), **results)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
