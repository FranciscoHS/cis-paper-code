"""Recompute Fig 2 per-feature MSE on the full training distribution.

The original Fig 2 conditions each feature's MSE on samples where that
feature is active with x > 0. This script instead evaluates the
*unconditional* per-feature MSE over the training distribution itself
(each feature active w.p. p = 0.02, active values uniform on (-1, 1)),
so inactive samples -- where the error is interference leakage -- and
negative-active samples count too.

It needs the trained weights, so it only covers exponents whose seedexp
checkpoint exists in weights/. It also refits the emulate-bias baseline
(a cheap 2-scalar fit) and evaluates it under the same convention.

Both the unconditional MSE and the unconditional L4 (the training
objective) are stored. Output npz (default data/seed_experiments_alldist.npz):

    expl4_{e}     ->  [n_seeds, F]  unconditional per-feature L4
    expmse_{e}    ->  [n_seeds, F]  unconditional per-feature MSE
    pf_bias_l4 / pf_bias_mse       -> [F]  emulate-bias baseline
    pf_donothing_l4 / pf_donothing_mse -> [F]  zero-output network
    meta          ->  json blob

plot_perfeature_violin.py --dist all reads this single file for both
--data and --baseline.

  python recompute_perfeature_alldist.py weights/seedexp_100f_50n_L*_10seeds_*.pt
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from feedback_experiments import emulate_bias_baseline
from small_models import DEVICE, generate_batch, random_embedding
from run_seed_experiments import make_eval_set, per_feature_mse, F, N, P


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weights", nargs="+",
                    help="seedexp .pt checkpoints (one per exponent)")
    ap.add_argument("--out", default="data/seed_experiments_alldist.npz")
    args = ap.parse_args()
    print(f"device: {DEVICE}")

    eval_set = make_eval_set(DEVICE)
    out = {}

    for path in args.weights:
        sd = torch.load(path, map_location=DEVICE, weights_only=False)
        if sd.get("residual", False):
            raise ValueError(f"{path}: residual checkpoint not supported here")
        exp = sd["loss_exp"]
        key = re.sub(r"\.0$", "", str(exp))
        W_E = None
        if sd.get("d_embed", 0):
            W_E = random_embedding(F, sd["d_embed"], sd["embed_seed"],
                                   device=DEVICE)
        W_in, W_out = sd["W_in"].to(DEVICE), sd["W_out"].to(DEVICE)
        for name, power in [("mse", 2), ("l4", 4)]:
            pf = per_feature_mse(W_in, W_out, eval_set, W_E=W_E,
                                 condition="all", power=power)
            out[f"exp{name}_{key}"] = pf
            print(f"  L{exp:g} {name}: mean={pf.mean():.3e}  "
                  f"CV={pf.std() / pf.mean():.3f}")

    # emulate-bias baseline: refit the two scalars, then evaluate unconditionally
    torch.manual_seed(31337)
    x_tr, y_tr = generate_batch(600_000, F, P)
    Wi_b, Wo_b, (a, c) = emulate_bias_baseline(x_tr, y_tr)
    print(f"  emulate-bias (a,c)=({a:.3f},{c:.4f})")
    Wi0 = torch.zeros(1, N, F, device=DEVICE)
    Wo0 = torch.zeros(1, F, N, device=DEVICE)
    for name, power in [("mse", 2), ("l4", 4)]:
        out[f"pf_bias_{name}"] = per_feature_mse(
            Wi_b.unsqueeze(0), Wo_b.unsqueeze(0), eval_set,
            condition="all", power=power)[0]
        out[f"pf_donothing_{name}"] = per_feature_mse(
            Wi0, Wo0, eval_set, condition="all", power=power)[0]
        print(f"  {name}: emulate-bias mean={out[f'pf_bias_{name}'].mean():.3e}  "
              f"do-nothing mean={out[f'pf_donothing_{name}'].mean():.3e}")
    print(f"  (analytic do-nothing: mse p/6 = {P / 6:.3e}, "
          f"l4 p/10 = {P / 10:.3e})")

    path = Path(args.out)
    path.parent.mkdir(exist_ok=True)
    np.savez(path, meta=json.dumps(dict(
        F=F, N=N, P=P, condition="all", bias_ac=[a, c],
        note="unconditional per-feature MSE on the training distribution; "
             "weights from the seedexp checkpoints listed in `sources`",
        sources=[str(w) for w in args.weights])), **out)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
