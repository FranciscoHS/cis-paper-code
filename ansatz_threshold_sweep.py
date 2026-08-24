"""Threshold robustness of the 3-scalar ansatz (paper, "A 3-parameter
description given a binary code").

The paper classifies an encoder entry as on-code when it exceeds 0.05 and
claims the description is robust to this threshold: varying it from 0.02 to
0.2 changes the mean codeword length from ~5.6 to ~5.2 and the fitted ansatz
loss only within a few percent. This script backs that claim with a saved
artifact: for each threshold tau and each of the 10 headline seeds, extract
the support M = (W_in > tau), fit the 3 scalars (a, b, c) exactly as in
table1_seed_spread.py, and record the L4 ratio to the trained network, the
mean codeword length, and how many codewords differ from the tau=0.05 ones.

Writes data/ansatz_threshold_sweep.json.

  python ansatz_threshold_sweep.py
"""
import json
from pathlib import Path

import numpy as np
import torch

from run_seed_experiments import make_eval_set, per_feature_mse
from small_models import generate_batch, DEVICE

F, N, P = 100, 50, 0.02
TAUS = [0.02, 0.05, 0.1, 0.15, 0.2]
REF_TAU = 0.05
STEPS = 15_000
CKPT = "weights/seedexp_100f_50n_L4_10seeds_100000steps.pt"
OUT = Path("data/ansatz_threshold_sweep.json")


def eval_l4(Wi, Wo, eval_set):
    pf = per_feature_mse(Wi.unsqueeze(0), Wo.unsqueeze(0), eval_set,
                         condition="all", power=4, f=F)[0]
    return float(pf.mean())


def fit(params, forward, steps=STEPS, lr=0.01):
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x, y = generate_batch(8192, F, P)
        Wi, Wo = forward()
        loss = ((torch.relu(x @ Wi.T) @ Wo.T - y).abs() ** 4).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        return [w.detach() for w in forward()]


def main():
    torch.manual_seed(0)
    sd = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    W_in_all, W_out_all = sd["W_in"].to(DEVICE), sd["W_out"].to(DEVICE)
    S = W_in_all.shape[0]
    eval_set = make_eval_set(DEVICE, f=F, p=P)

    results = {"meta": {"F": F, "N": N, "P": P, "taus": TAUS,
                        "ref_tau": REF_TAU, "steps": STEPS, "seeds": S,
                        "ckpt": CKPT}}
    for tau in TAUS:
        row = {"ratio": [], "K_mean": [], "frac_codewords_changed": [],
               "abc": []}
        for s in range(S):
            Wi_t, Wo_t = W_in_all[s], W_out_all[s]
            trained = eval_l4(Wi_t, Wo_t, eval_set)
            M = (Wi_t > tau).float()                      # (N, F) support
            M_ref = (Wi_t > REF_TAU)
            row["K_mean"].append(float(M.sum(0).mean()))
            row["frac_codewords_changed"].append(
                float((M.bool().sum(0) != M_ref.sum(0)).float().mean()))

            a = torch.tensor(0.85, device=DEVICE, requires_grad=True)
            b = torch.tensor(-0.04, device=DEVICE, requires_grad=True)
            c = torch.tensor(1.9, device=DEVICE, requires_grad=True)
            PINV_M = torch.linalg.pinv(M)
            Wi, Wo = fit([a, b, c],
                         lambda: (a * M + b * (1 - M), c * PINV_M))
            row["ratio"].append(eval_l4(Wi, Wo, eval_set) / trained)
            row["abc"].append([a.item(), b.item(), c.item()])
            print(f"tau={tau} seed {s}: ratio={row['ratio'][-1]:.3f} "
                  f"K={row['K_mean'][-1]:.2f} "
                  f"changed={row['frac_codewords_changed'][-1]:.2f}",
                  flush=True)
        results[f"tau_{tau}"] = row
        r = np.array(row["ratio"])
        print(f"== tau={tau}: ratio {r.mean():.3f} +- {r.std():.3f}  "
              f"K {np.mean(row['K_mean']):.2f}  "
              f"changed {np.mean(row['frac_codewords_changed']):.2f}",
              flush=True)

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
