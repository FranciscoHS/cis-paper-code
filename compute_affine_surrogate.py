"""Affine-part reference: per-feature task loss of each trained network's own
best affine approximation.

For every cell (p, N) of the sweep and every seed, fit an affine surrogate
y ~ Ax + b to the trained network's outputs by least squares on
on-distribution samples (the affinization of the network's function), then
evaluate the surrogate's per-feature L4 and MSE on the task with fresh
samples. A feature only counts as computed under the criterion when the
trained network beats, in addition to the constant and width-realizable
linear references, its own affine part by the margin: if it does not, the
feature's performance is attributable to an affine map and is no evidence of
non-linear computation.

Writes data/affine_surrogate.npz with, per cell tag p{p:g}_N{n}:
    sur_l4_{tag}   -> [S, F]  surrogate per-feature L4 on the task
    sur_mse_{tag}  -> [S, F]  surrogate per-feature MSE on the task
    sur_r2_{tag}   -> [S]     fraction of net output variance captured

  python compute_affine_surrogate.py
"""
import json
from pathlib import Path

import numpy as np
import torch

from small_models import DEVICE

F = 100
P_LIST = [0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.16, 0.24, 0.32, 0.48, 0.64,
          0.96, 1.0]
N_LIST = [200, 100, 80, 66, 50, 40, 33, 25, 20]
FIT_SAMPLES = 40_000
EVAL_SAMPLES = 400_000
EVAL_CHUNK = 50_000
WDIR = Path("weights/sweep")
OUT = Path("data/affine_surrogate.npz")


def batch(nb, p, gen):
    mask = (torch.rand(nb, F, device=DEVICE, generator=gen) < p).float()
    x = mask * (torch.rand(nb, F, device=DEVICE, generator=gen) * 2 - 1)
    return x, torch.relu(x)


def main():
    print(f"device: {DEVICE}")
    results = {}
    if OUT.exists():
        prev = np.load(OUT, allow_pickle=True)
        results = {k: prev[k] for k in prev.files if k != "meta"}
        print(f"resuming: {len(results)} arrays")
    for p in P_LIST:
        for n in N_LIST:
            tag = f"p{p:g}_N{n}"
            if f"sur_l4_{tag}" in results:
                continue
            wpath = WDIR / f"sweep_F100_N{n}_p{p:g}_L4_5seeds_100000steps.pt"
            sd = torch.load(wpath, map_location=DEVICE, weights_only=False)
            W_in, W_out = sd["W_in"].to(DEVICE), sd["W_out"].to(DEVICE)
            S = W_in.shape[0]
            gen = torch.Generator(device=DEVICE).manual_seed(1234)
            sur_l4 = np.zeros((S, F))
            sur_mse = np.zeros((S, F))
            sur_r2 = np.zeros(S)
            for s in range(S):
                x, _ = batch(FIT_SAMPLES, p, gen)
                yhat = torch.relu(x @ W_in[s].T) @ W_out[s].T
                X = torch.cat([x, torch.ones(FIT_SAMPLES, 1, device=DEVICE)],
                              dim=1)
                sol = torch.linalg.lstsq(X, yhat).solution      # [F+1, F]
                ysur = X @ sol
                sur_r2[s] = (1 - ((yhat - ysur) ** 2).mean()
                             / (yhat ** 2).mean()).item()
                l4 = torch.zeros(F, device=DEVICE)
                mse = torch.zeros(F, device=DEVICE)
                for _ in range(EVAL_SAMPLES // EVAL_CHUNK):
                    xe, ye = batch(EVAL_CHUNK, p, gen)
                    Xe = torch.cat([xe, torch.ones(EVAL_CHUNK, 1,
                                                   device=DEVICE)], dim=1)
                    err = (Xe @ sol - ye).abs()
                    l4 += (err ** 4).mean(dim=0)
                    mse += (err ** 2).mean(dim=0)
                sur_l4[s] = (l4 / (EVAL_SAMPLES // EVAL_CHUNK)).cpu().numpy()
                sur_mse[s] = (mse / (EVAL_SAMPLES // EVAL_CHUNK)).cpu().numpy()
            results[f"sur_l4_{tag}"] = sur_l4
            results[f"sur_mse_{tag}"] = sur_mse
            results[f"sur_r2_{tag}"] = sur_r2
            print(f"{tag}: sur L4 {sur_l4.mean():.3e}  r2 {sur_r2.mean():.3f}",
                  flush=True)
            meta = dict(F=F, p_list=P_LIST, n_list=N_LIST,
                        fit_samples=FIT_SAMPLES, eval_samples=EVAL_SAMPLES,
                        note="least-squares affinization of each trained "
                             "network, scored on the task per feature")
            np.savez(OUT, meta=json.dumps(meta), **results)
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
