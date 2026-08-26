"""Best width-matched LINEAR reference for the computed-features criterion.

A network that uses its ReLUs in +/- pairs is exactly linear end to end and
implements an arbitrary rank-floor(N/2) linear map with N neurons. Such a
network does no nonlinear computation, so the criterion's reference should be
at least this strong (a reviewer counterexample shows the best-constant
reference is passed by these linear networks).

For each cell (p, N) of the sweep grid we fit the best rank-floor(N/2) linear
map W = A @ B under mean elementwise L4 loss on the cell's input distribution
and record its per-feature L4 loss. Writes data/linear_ref.json with, per
cell, the mean and per-feature losses and a uniformity check.

  python fit_linear_ref.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from small_models import generate_batch, DEVICE

F = 100
P_LIST = [0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.16, 0.24, 0.32, 0.48, 0.64, 0.96]
N_LIST = [80, 66, 50, 40, 33, 25, 20]
STEPS = 4000
EVAL_SAMPLES = 400_000
OUT = Path("data/linear_ref.json")


def fit_cell(p, k):
    torch.manual_seed(0)
    A = (torch.randn(F, k, device=DEVICE) / F**0.5).requires_grad_()
    B = (torch.randn(k, F, device=DEVICE) / F**0.5).requires_grad_()
    opt = torch.optim.Adam([A, B], lr=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for _ in range(STEPS):
        x, y = generate_batch(8192, F, p)
        loss = ((x @ (A @ B).T - y).abs() ** 4).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        pf = torch.zeros(F, device=DEVICE)
        n_chunks = EVAL_SAMPLES // 50_000
        for _ in range(n_chunks):
            x, y = generate_batch(50_000, F, p)
            pf += ((x @ (A @ B).T - y).abs() ** 4).mean(dim=0)
        pf = (pf / n_chunks).cpu().numpy()
    return pf


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p", type=float, nargs="+", default=P_LIST)
    ap.add_argument("--n-list", type=int, nargs="+", default=N_LIST)
    args = ap.parse_args()
    print(f"device: {DEVICE}")
    results = {}
    if OUT.exists():
        results = json.loads(OUT.read_text())
        done = [k for k in results if k != "meta"]
        print(f"resuming: {len(done)} cells already in {OUT}")
    meta = results.get("meta", {"F": F, "steps": STEPS, "rank": "floor(N/2)",
                               "note": "best rank-floor(N/2) linear map per "
                                       "cell, fit under mean elementwise L4"})
    meta["p_list"] = sorted(set(meta.get("p_list", [])) | set(args.p))
    meta["n_list"] = sorted(set(meta.get("n_list", [])) | set(args.n_list),
                            reverse=True)
    results["meta"] = meta
    for p in args.p:
        for n in args.n_list:
            if f"p{p:g}_N{n}" in results:
                continue
            k = n // 2
            pf = fit_cell(p, k)
            cv = float(pf.std() / pf.mean())
            results[f"p{p:g}_N{n}"] = {
                "mean": float(pf.mean()), "pf": pf.tolist(),
                "pf_cv": cv, "rank": k}
            print(f"p={p:g} N={n} (rank {k}): mean L4 {pf.mean():.3e} "
                  f"per-feature CV {cv:.3f}", flush=True)
            OUT.write_text(json.dumps(results))
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
