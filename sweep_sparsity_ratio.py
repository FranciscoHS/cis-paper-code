"""Phase-diagram sweep over sparsity p and feature-to-neuron ratio F/N.

Trains the axis-aligned compressed-computation model (F=100 features,
L4 loss, 5 seeds per cell, same recipe as run_seed_experiments.py) on a
grid of sparsities and hidden widths, and records the per-feature L4
loss on the full training distribution plus a per-cell emulate-bias
baseline. Analytic references per cell: do-nothing = p/10 per feature;
naive = p/10 on the dropped F-N features (0 on the represented ones).

Resumable: a cell whose weight checkpoint already exists is loaded and
re-evaluated instead of retrained, and the output npz is rewritten
after every cell.

Output npz keys, per cell (tags p{p:g}_N{n}):
    pf_l4_{tag}    -> [S, F]  per-feature L4, unconditional
    pf_mse_{tag}   -> [S, F]  per-feature MSE, unconditional
    pf_xpos_{tag}  -> [S, F]  per-feature MSE on x>0 (old convention)
    bias_l4_{tag}  -> [F]     emulate-bias baseline, per-feature L4
    bias_ac_{tag}  -> [2]     fitted (a, c) of the emulate-bias baseline

  python sweep_sparsity_ratio.py            # full grid
  python sweep_sparsity_ratio.py --p 0.02 --n-list 50 25   # subset
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_seed_experiments import (BATCH, DEVICE, LR, MASTER_SEED, STEPS,
                                  make_eval_set, per_feature_mse, train_seeds)

F = 100
LOSS_EXP = 4.0
SEEDS = 5
P_LIST = [0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64]
N_LIST = [80, 66, 50, 40, 33, 25, 20]


def emulate_bias_fit(f, n, p, eval_set, device, steps=4000):
    """Bhagat 'naive + offset' baseline for arbitrary (f, n, p): features
    0..n-1 represented by identity, the rest output a constant offset.
    Fits the two scalars (a, c) under the cell's L4 objective."""
    torch.manual_seed(31337)
    rep = torch.arange(min(n, f))  # n >= f: all features represented
    W_in = torch.zeros(n, f, device=device)
    W_in[rep, rep] = 1.0
    rep_mask = torch.zeros(f, n, device=device)
    rep_mask[rep, rep] = 1.0
    off_mask = torch.ones(f, n, device=device)
    off_mask[rep] = 0.0

    a = torch.tensor(1.0, device=device, requires_grad=True)
    c = torch.tensor(0.0, device=device, requires_grad=True)
    opt = torch.optim.Adam([a, c], lr=0.01)
    for _ in range(steps):
        mask = (torch.rand(8192, f, device=device) < p).float()
        x = mask * (torch.rand(8192, f, device=device) * 2 - 1)
        y = torch.relu(x)
        W_out = a * rep_mask + c * off_mask
        yhat = torch.relu(x @ W_in.T) @ W_out.T
        loss = ((yhat - y).abs() ** LOSS_EXP).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        W_out = (a * rep_mask + c * off_mask)
    pf = per_feature_mse(W_in.unsqueeze(0), W_out.unsqueeze(0), eval_set,
                         condition="all", power=4, f=f)[0]
    return pf, (a.item(), c.item())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p", type=float, nargs="+", default=P_LIST)
    ap.add_argument("--n-list", type=int, nargs="+", default=N_LIST)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--out", default="data/sweep_sparsity_ratio.npz")
    ap.add_argument("--weights-dir", default="weights/sweep")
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

    total = len(args.p) * len(args.n_list)
    cell = 0
    for p in args.p:
        eval_set = make_eval_set(DEVICE, f=F, p=p)
        for n in args.n_list:
            cell += 1
            tag = f"p{p:g}_N{n}"
            wpath = wdir / (f"sweep_F{F}_N{n}_p{p:g}_L{LOSS_EXP:g}_"
                            f"{args.seeds}seeds_{args.steps}steps.pt")
            print(f"=== [{cell}/{total}] {tag} ===", flush=True)
            if wpath.exists():
                sd = torch.load(wpath, map_location=DEVICE,
                                weights_only=False)
                W_in, W_out = sd["W_in"].to(DEVICE), sd["W_out"].to(DEVICE)
                print("  loaded existing checkpoint", flush=True)
            else:
                W_in, W_out, _ = train_seeds(LOSS_EXP, args.seeds,
                                             args.steps, DEVICE,
                                             f=F, n=n, p=p)
                torch.save({"W_in": W_in.cpu(), "W_out": W_out.cpu(),
                            "F": F, "N": n, "p": p, "loss_exp": LOSS_EXP,
                            "seeds": args.seeds, "steps": args.steps,
                            "master_seed": MASTER_SEED, "d_embed": 0},
                           wpath)
            for name, cond, power in [("l4", "all", 4), ("mse", "all", 2),
                                      ("xpos", "xpos", 2)]:
                results[f"pf_{name}_{tag}"] = per_feature_mse(
                    W_in, W_out, eval_set, condition=cond, power=power, f=F)
            if f"bias_l4_{tag}" not in results:
                pf_b, ac = emulate_bias_fit(F, n, p, eval_set, DEVICE)
                results[f"bias_l4_{tag}"] = pf_b
                results[f"bias_ac_{tag}"] = np.array(ac)
            l4 = results[f"pf_l4_{tag}"]
            cv = (l4.std(axis=1) / l4.mean(axis=1)).mean()
            naive_mean = (1 - n / F) * p / 10
            print(f"  L4 mean={l4.mean():.3e}  CV={cv:.3f}  "
                  f"vs naive {naive_mean:.3e} "
                  f"({naive_mean / l4.mean():.1f}x)  "
                  f"bias {results[f'bias_l4_{tag}'].mean():.3e}", flush=True)
            meta = dict(F=F, loss_exp=LOSS_EXP, seeds=args.seeds,
                        steps=args.steps, lr=LR, batch=BATCH,
                        master_seed=MASTER_SEED, p_list=args.p,
                        n_list=args.n_list,
                        note="axis-aligned; per-feature metrics on the full "
                             "training distribution; emulate-bias fitted "
                             "per cell under L4")
            np.savez(out_path, meta=json.dumps(meta), **results)
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
