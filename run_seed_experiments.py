"""Train many (loss-exponent, seed) toy models and dump per-feature MSE.

For each loss exponent we train ``--seeds`` independent nets, vectorized over
the seed axis (one big batched matmul), then evaluate per-feature MSE on a
shared fixed eval set. Results are written to a single .npz:

    exp_{e}    ->  float array [n_seeds, F]   per-feature MSE on x>0
    expall_{e} ->  float array [n_seeds, F]   per-feature MSE, unconditional
                                              (full training distribution)
    expl4_{e}  ->  float array [n_seeds, F]   per-feature L4, unconditional
    meta       ->  json blob with the training recipe

Seeds vary BOTH the weight init and the training data: each net trains on its
own fresh per-step data stream (its slice of the batched data tensor). Across
exponents the master seed is reset, so seed s sees the same init + data stream
for every exponent (a paired design that isolates the effect of the exponent).

This matches train_from_scratch.py's recipe (Adam lr 0.01, cosine annealing,
batch 8192, 100k steps, F=100 N=50 p=0.02, same init scales) except that data
is streamed fresh each step rather than sampled from a fixed 800k pool.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from small_models import random_embedding

F, N, P = 100, 50, 0.02
STEPS = 100_000
LR = 0.01
BATCH = 8192
MASTER_SEED = 0
D_EMBED = 1000           # Braun et al. embedding dimension (0 = axis-aligned)
EMBED_SEED = 12345       # fixed embedding shared across all seeds
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# eval set (shared across all nets for a clean comparison)
EVAL_SEED = 9999
EVAL_BATCHES = 100
EVAL_BATCH = 2048


def gen_batch(n_seeds, batch, device, f=F, p=P):
    """Sparse Bernoulli-Uniform batch of shape [n_seeds, batch, f]."""
    mask = (torch.rand(n_seeds, batch, f, device=device) < p).float()
    vals = torch.rand(n_seeds, batch, f, device=device) * 2 - 1
    x = mask * vals
    return x, torch.relu(x)


def make_eval_set(device, f=F, p=P):
    """Fixed eval batches shared by every trained net (no seed axis)."""
    g = torch.Generator(device=device).manual_seed(EVAL_SEED)
    batches = []
    for _ in range(EVAL_BATCHES):
        mask = (torch.rand(EVAL_BATCH, f, device=device, generator=g) < p).float()
        vals = torch.rand(EVAL_BATCH, f, device=device, generator=g) * 2 - 1
        x = mask * vals
        batches.append((x, torch.relu(x)))
    return batches


def train_seeds(loss_exp, n_seeds, steps, device, W_E=None, residual=False,
                f=F, n=N, p=P):
    """Train n_seeds nets for one loss exponent, vectorized over seeds.

    With W_E (F, d) the model reads/writes a d-dim residual stream:
        y = relu((x @ W_E) @ W_in.T) @ W_out.T @ W_E.T
    W_in/W_out then have inner dim d instead of F. Returns (W_in, W_out) with
    shapes [S, N, d] / [S, d, N]  (d = F when W_E is None).

    residual=True restores Braun et al.'s original architecture: the MLP
    output is added to the residual stream, out = W_E.T (W_E x + MLP(W_E x)),
    and the target becomes y = x + relu(x) (their task).
    """
    if residual and W_E is None:
        raise ValueError("residual=True requires an embedding (d_embed > 0)")
    torch.manual_seed(MASTER_SEED)
    S = n_seeds
    d = f if W_E is None else W_E.shape[1]
    W_in = (torch.rand(S, n, d, device=device) * 0.2 - 0.1).requires_grad_()
    W_out = (torch.rand(S, d, n, device=device) * 0.3 - 0.15).requires_grad_()
    opt = torch.optim.Adam([W_in, W_out], lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    log_every = max(1, steps // 5)
    hist_every = 10                 # loss curve resolution (no host sync)
    loss_hist = []
    for step in range(steps):
        x, y = gen_batch(S, BATCH, device, f=f, p=p)
        r = x if W_E is None else x @ W_E               # [S,B,F] -> [S,B,d]
        h = torch.relu(torch.einsum("snd,sbd->sbn", W_in, r))
        out_r = torch.einsum("sdn,sbn->sbd", W_out, h)
        if residual:
            out_r = out_r + r
            y = x + y                                   # target x + relu(x)
        out = out_r if W_E is None else out_r @ W_E.T    # [S,B,d] -> [S,B,F]
        err = (out - y).abs()
        if loss_exp > 8:
            # Large p needs two fixes: float64 (float32 underflows |err|^p to
            # zero gradient once err < ~0.4 for p=100) and minimizing the
            # p-norm mean(err^p)^(1/p) instead of mean(err^p) — same minimizer,
            # but raw gradients scale like p*err^(p-1) and diverge as soon as
            # any err > 1, which NaNs the run.
            loss = (err.double() ** loss_exp).mean() ** (1.0 / loss_exp)
        else:
            loss = (err ** loss_exp).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % hist_every == 0:
            loss_hist.append(loss.detach())
        if (step + 1) % log_every == 0 or step + 1 == steps:
            print(f"  exp={loss_exp:<4} step {step + 1:>6}/{steps}  "
                  f"L{loss_exp} = {loss.item():.4e}", flush=True)
    loss_hist = torch.stack(loss_hist).float().cpu().numpy()
    return W_in.detach(), W_out.detach(), loss_hist


@torch.no_grad()
def per_feature_mse(W_in, W_out, eval_set, W_E=None, condition="xpos",
                    power=2, residual=False, f=F):
    """Per-feature mean |error|^power per seed.
    W_in:[S,N,d]  W_out:[S,d,N]  ->  [S, F].

    condition="xpos": conditioned on the feature being active with x > 0
    (the original Fig 2 convention).
    condition="all": unconditional over the full training distribution --
    inactive and negative-active samples included.
    power=2 gives the MSE; power=4 the per-feature L4 loss.
    """
    S = W_in.shape[0]
    err = torch.zeros(S, f, device=W_in.device)
    cnt = torch.zeros(f, device=W_in.device)
    for x, y in eval_set:                       # x,y: [B, F] shared
        r = x if W_E is None else x @ W_E       # [B,F] -> [B,d]
        h = torch.relu(torch.einsum("snd,bd->sbn", W_in, r))
        out_r = torch.einsum("sdn,sbn->sbd", W_out, h)
        if residual:
            out_r = out_r + r.unsqueeze(0)
            y = x + y                           # target x + relu(x)
        out = out_r if W_E is None else out_r @ W_E.T
        if condition == "xpos":
            w = (x > 0).float()                 # [B, F]
        elif condition == "all":
            w = torch.ones_like(x)
        else:
            raise ValueError(f"unknown condition {condition!r}")
        err += ((out - y).abs() ** power * w.unsqueeze(0)).sum(dim=1)
        cnt += w.sum(dim=0)
    return (err / cnt.clamp_min(1).unsqueeze(0)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exponents", type=float, nargs="+",
                    default=[1, 2, 2.5, 3, 4, 6, 8])
    ap.add_argument("--seeds", type=int, default=10,
                    help="nets per exponent (fig1 uses 10; fig2 uses first 5)")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--d-embed", type=int, default=D_EMBED,
                    help="residual-stream dim for the fixed Braun embedding; "
                         "0 = axis-aligned (original setup)")
    ap.add_argument("--embed-seed", type=int, default=EMBED_SEED)
    ap.add_argument("--residual", action="store_true",
                    help="restore Braun et al.'s residual stream: the MLP "
                         "output is added to W_E x and the target becomes "
                         "y = x + relu(x); requires --d-embed > 0")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--save-weights", type=str, default=None, metavar="DIR",
                    help="also save trained W_in/W_out (all seeds) per "
                         "exponent as a .pt in DIR")
    args = ap.parse_args()

    print(f"device: {DEVICE}")
    W_E = None
    if args.d_embed > 0:
        W_E = random_embedding(F, args.d_embed, args.embed_seed, device=DEVICE)
        print(f"fixed embedding W_E {tuple(W_E.shape)} (seed {args.embed_seed}), "
              f"shared across all seeds")
    out_path = args.out or ("data/seed_experiments_embedded.npz" if W_E is not None
                            else "data/seed_experiments.npz")
    eval_set = make_eval_set(DEVICE)

    perfeat = {}
    perfeat_all = {}
    perfeat_l4 = {}
    for exp in args.exponents:
        print(f"=== loss exponent {exp} ({args.seeds} seeds) ===", flush=True)
        W_in, W_out, loss_hist = train_seeds(exp, args.seeds, args.steps,
                                             DEVICE, W_E=W_E,
                                             residual=args.residual)
        mse = per_feature_mse(W_in, W_out, eval_set, W_E=W_E,
                              residual=args.residual)               # [S, F]
        cv = mse.std(axis=1, ddof=0) / mse.mean(axis=1)
        print(f"  per-feature MSE mean={mse.mean():.4e}  "
              f"CV per seed: mean={cv.mean():.3f} std={cv.std(ddof=1):.3f}",
              flush=True)
        perfeat[str(exp)] = mse
        perfeat_all[str(exp)] = per_feature_mse(W_in, W_out, eval_set,
                                                W_E=W_E, condition="all",
                                                residual=args.residual)
        perfeat_l4[str(exp)] = per_feature_mse(W_in, W_out, eval_set,
                                               W_E=W_E, condition="all",
                                               power=4,
                                               residual=args.residual)
        if args.save_weights:
            wdir = Path(args.save_weights)
            wdir.mkdir(exist_ok=True)
            tag = "" if W_E is None else f"_d{args.d_embed}"
            tag += "res" if args.residual else ""
            wpath = wdir / (f"seedexp_100f_50n{tag}_L{exp:g}_{args.seeds}seeds_"
                            f"{args.steps}steps.pt")
            torch.save({"W_in": W_in.cpu(), "W_out": W_out.cpu(),
                        "loss_exp": exp, "seeds": args.seeds,
                        "steps": args.steps, "master_seed": MASTER_SEED,
                        "d_embed": 0 if W_E is None else args.d_embed,
                        "embed_seed": args.embed_seed,
                        "residual": args.residual,
                        "loss_hist": loss_hist, "loss_hist_every": 10}, wpath)
            print(f"  weights -> {wpath}", flush=True)

    meta = dict(F=F, N=N, P=P, steps=args.steps, lr=LR, batch=BATCH,
                master_seed=MASTER_SEED, seeds=args.seeds,
                exponents=args.exponents, eval_seed=EVAL_SEED,
                eval_batches=EVAL_BATCHES, eval_batch=EVAL_BATCH,
                d_embed=(0 if W_E is None else args.d_embed),
                embed_seed=args.embed_seed,
                residual=args.residual,
                note="data streamed fresh per step; seeds vary init+data; "
                     "eval set shared across all nets; fixed Braun embedding "
                     "shared across seeds when d_embed>0")
    out = Path(out_path)
    out.parent.mkdir(exist_ok=True)
    np.savez(out, meta=json.dumps(meta),
             **{f"exp_{k}": v for k, v in perfeat.items()},
             **{f"expall_{k}": v for k, v in perfeat_all.items()},
             **{f"expl4_{k}": v for k, v in perfeat_l4.items()})
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
