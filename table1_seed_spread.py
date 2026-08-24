"""Seed spread for the fit-based rows of Table 1 (impact decomposition).

For each of the 10 seeds of the headline axis-aligned L4 checkpoint, rebuild
the constructions of Table 1 that derive from the trained network and report
their L4 loss relative to that seed's trained loss:

  pinv_swap    : full trained encoder, decoder = c * pinv(W_in), c fitted
  scalars_pinv : trained support, 3 scalars (a, b, c), pinv decoder
  free_pinv    : trained support sign pattern free per-entry encoder,
                 decoder = c * pinv(encoder) (pinv inside the graph)
  scalars_dec  : trained support, 3 scalars for the encoder, free decoder

Writes data/table1_seed_spread.json with the per-seed ratios.

  python table1_seed_spread.py
"""
import json
from pathlib import Path

import numpy as np
import torch

from run_seed_experiments import make_eval_set, per_feature_mse
from small_models import generate_batch, DEVICE

F, N, P = 100, 50, 0.02
THRESH = 0.05
STEPS = 15_000
CKPT = "weights/seedexp_100f_50n_L4_10seeds_100000steps.pt"
OUT = Path("data/table1_seed_spread.json")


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

    rows = {k: [] for k in ["trained", "pinv_swap", "scalars_pinv",
                            "free_pinv", "scalars_dec"]}
    for s in range(S):
        Wi_t, Wo_t = W_in_all[s], W_out_all[s]
        trained = eval_l4(Wi_t, Wo_t, eval_set)
        rows["trained"].append(trained)
        M = (Wi_t > THRESH).float()                       # (N, F) support
        PINV_t = torch.linalg.pinv(Wi_t)                  # (F, N)

        # pinv swap: only the decoder scale is fitted
        c = torch.tensor(1.0, device=DEVICE, requires_grad=True)
        Wi, Wo = fit([c], lambda: (Wi_t, c * PINV_t), steps=3000)
        rows["pinv_swap"].append(eval_l4(Wi, Wo, eval_set) / trained)

        # 3 scalars + pinv decoder
        a = torch.tensor(0.85, device=DEVICE, requires_grad=True)
        b = torch.tensor(-0.04, device=DEVICE, requires_grad=True)
        c = torch.tensor(1.9, device=DEVICE, requires_grad=True)
        PINV_M = torch.linalg.pinv(M)
        Wi, Wo = fit([a, b, c], lambda: (a * M + b * (1 - M), c * PINV_M))
        rows["scalars_pinv"].append(eval_l4(Wi, Wo, eval_set) / trained)

        # free per-entry encoder, pinv decoder (pinv in the graph)
        W = Wi_t.clone().requires_grad_(True)
        c = torch.tensor(1.9, device=DEVICE, requires_grad=True)
        Wi, Wo = fit([W, c], lambda: (W, c * torch.linalg.pinv(W)))
        rows["free_pinv"].append(eval_l4(Wi, Wo, eval_set) / trained)

        # 3 scalars encoder, free decoder
        a = torch.tensor(0.85, device=DEVICE, requires_grad=True)
        b = torch.tensor(-0.04, device=DEVICE, requires_grad=True)
        Wd = (1.9 * PINV_M).clone().requires_grad_(True)
        Wi, Wo = fit([a, b, Wd], lambda: (a * M + b * (1 - M), Wd))
        rows["scalars_dec"].append(eval_l4(Wi, Wo, eval_set) / trained)

        print(f"seed {s}: " + "  ".join(
            f"{k}={rows[k][-1]:.3f}" for k in rows if k != "trained"),
            flush=True)

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=2))
    for k, v in rows.items():
        if k == "trained":
            continue
        v = np.array(v)
        print(f"{k}: mean {v.mean():.3f}  std {v.std():.3f}")
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
