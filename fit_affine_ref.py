"""Best width-matched AFFINE reference for the computed-features criterion.

Replaces the constant + bias-free-linear reference pair: the reference class
is now the affine maps y = Wx + c with rank(W) <= N, which subsumes both
(W = 0 gives constants, c = 0 gives linear maps). Rank N (not floor(N/2)) and
a free offset make the reference an upper bound on every affine input--output
map the architecture can realize or approximate: any affine map realized by
the network factors through its N neurons (rank <= N), and in the dense
regime the network emulates exactly such maps -- each preactivation
concentrates, so ReLU(z) = z/2 + |z|/2 ~ z/2 + const, i.e. a rank-N linear
term plus an emulated offset.

For each cell (p, N) of the sweep grid we fit W = A @ B (k = min(N, F)) and
offset c under mean elementwise L^power loss on the cell's input distribution
and record the per-feature losses. Writes data/affine_ref.json (resumable).

  python fit_affine_ref.py                          # full grid, L4
  python fit_affine_ref.py --p 0.02 --n-list 50 --power 2 \
      --out data/affine_ref_mse.json                # MSE refit of one cell
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from small_models import generate_batch, DEVICE

F = 100
P_LIST = [0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.16, 0.24, 0.32, 0.48, 0.64,
          0.96, 1.0]
N_LIST = [200, 100, 80, 66, 50, 40, 33, 25, 20]
STEPS = 4000
EVAL_SAMPLES = 400_000


def fit_cell(p, k, power):
    torch.manual_seed(0)
    A = (torch.randn(F, k, device=DEVICE) / F**0.5).requires_grad_()
    B = (torch.randn(k, F, device=DEVICE) / F**0.5).requires_grad_()
    c = torch.zeros(F, device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([A, B, c], lr=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for _ in range(STEPS):
        x, y = generate_batch(8192, F, p)
        loss = ((x @ (A @ B).T + c - y).abs() ** power).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        pf = torch.zeros(F, device=DEVICE)
        n_chunks = EVAL_SAMPLES // 50_000
        for _ in range(n_chunks):
            x, y = generate_batch(50_000, F, p)
            pf += ((x @ (A @ B).T + c - y).abs() ** power).mean(dim=0)
        pf = (pf / n_chunks).cpu().numpy()
        c_norm = float(c.abs().mean())
    return pf, c_norm


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p", type=float, nargs="+", default=P_LIST)
    ap.add_argument("--n-list", type=int, nargs="+", default=N_LIST)
    ap.add_argument("--power", type=float, default=4.0)
    ap.add_argument("--out", default="data/affine_ref.json")
    args = ap.parse_args()
    out = Path(args.out)
    print(f"device: {DEVICE}")
    results = {}
    if out.exists():
        results = json.loads(out.read_text())
        print(f"resuming: {len([k for k in results if k != 'meta'])} cells")
    meta = results.get("meta", {"F": F, "steps": STEPS, "rank": "min(N, F)",
                               "power": args.power,
                               "note": "best affine map (rank-min(N,F) linear "
                                       "+ free offset) per cell, fit under "
                                       "mean elementwise L^power"})
    meta["p_list"] = sorted(set(meta.get("p_list", [])) | set(args.p))
    meta["n_list"] = sorted(set(meta.get("n_list", [])) | set(args.n_list),
                            reverse=True)
    results["meta"] = meta
    for p in args.p:
        for n in args.n_list:
            if f"p{p:g}_N{n}" in results:
                continue
            k = min(n, F)
            pf, c_norm = fit_cell(p, k, args.power)
            cv = float(pf.std() / pf.mean())
            results[f"p{p:g}_N{n}"] = {
                "mean": float(pf.mean()), "pf": pf.tolist(),
                "pf_cv": cv, "rank": k, "offset_mean_abs": c_norm}
            print(f"p={p:g} N={n} (rank {k}): mean L{args.power:g} "
                  f"{pf.mean():.3e} CV {cv:.3f} |c| {c_norm:.3f}", flush=True)
            out.write_text(json.dumps(results))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
