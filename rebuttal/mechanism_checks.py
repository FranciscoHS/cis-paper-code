"""ICLR rebuttal E1: re-run the full mechanism checks away from the main point.

For each configuration (checkpoint + sparsity p), on the effective axis-aligned
weights W_in (N, F) / W_out (F, N):

  codewords   on/off encoder values, codeword length K (per feature) and
              neuron degree (per neuron), threshold 0.05 as in the paper
  swap        swap-test pass rate (swap_test.py) and random-subset null
              (swap_null.py)
  decoder     Frobenius cosine(W_out, pinv(W_in)); loss of the trained encoder
              with decoder c * pinv(W_in) (Table 1 "pinv swap")
  ansatz      3 scalars on the trained support, a*M + b*(1-M), decoder
              c * pinv(M) (Table 1 "scalars_pinv"), fitted under L4
  baselines   trained per-feature L4 mean and CV; naive (analytic); emulate-
              bias (fitted, axis-aligned F=100 configs only)

All loss ratios are relative to the same seed's trained network, on the
training distribution of that configuration. Ansatz fitting is vectorised over
seeds. Writes data/rebuttal_mechanism_checks.json.

  python rebuttal/mechanism_checks.py                 # all configs
  python rebuttal/mechanism_checks.py --only main     # validation on headline
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_seed_experiments import make_eval_set, per_feature_mse  # noqa: E402
from small_models import random_embedding  # noqa: E402
from swap_test import swap_test  # noqa: E402
from swap_null import null_test  # noqa: E402
from sweep_sparsity_ratio import emulate_bias_fit  # noqa: E402

TAU = 0.05
ANSATZ_STEPS = 15_000
DEV = torch.device("cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available() else "cpu")

CONFIGS = {
    # name: (checkpoint, p, embed (F, d) or None, residual)
    "main":      ("weights/seedexp_100f_50n_L4_10seeds_100000steps.pt", 0.02, None, False),
    "p0.08_N50": ("weights/rebuttal/cell_F100_N50_p0.08_L4_10seeds_100000steps.pt", 0.08, None, False),
    "p0.02_N25": ("weights/rebuttal/cell_F100_N25_p0.02_L4_10seeds_100000steps.pt", 0.02, None, False),
    "p0.005_N50": ("weights/rebuttal/cell_F100_N50_p0.005_L4_10seeds_100000steps.pt", 0.005, None, False),
    "p0.32_N50": ("weights/rebuttal/cell_F100_N50_p0.32_L4_10seeds_100000steps.pt", 0.32, None, False),
    "F1000_N500_axis": ("weights/rebuttal/cell_F1000_N500_p0.02_L4_3seeds_100000steps.pt", 0.02, None, False),
    "F1000_N500_d500": ("weights/dim_F1000_N500_d500_L4_100000steps.pt", 0.02, (1000, 500), False),
    "F100_N50_d50": ("weights/dim_F100_N50_d50_L4_100000steps.pt", 0.02, (100, 50), False),
    "residual_d1000": ("weights/seedexp_100f_50n_d1000res_L4_10seeds_100000steps.pt", 0.02, (100, 1000), True),
}


def ms(v):
    v = np.asarray(v, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std()),
            "min": float(v.min()), "max": float(v.max()),
            "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95))}


def gen(S_batch, F, p):
    mask = (torch.rand(S_batch, F, device=DEV) < p).float()
    x = mask * (torch.rand(S_batch, F, device=DEV) * 2 - 1)
    return x, torch.relu(x)


def fit_batched(params, forward, F, p, steps):
    """forward() -> (Wi [S,N,F], Wo [S,F,N]); L4 loss summed over seeds."""
    opt = torch.optim.Adam(params, lr=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x, y = gen(8192, F, p)
        Wi, Wo = forward()
        h = torch.relu(torch.einsum("snf,bf->sbn", Wi, x))
        out = torch.einsum("sfn,sbn->sbf", Wo, h)
        loss = ((out - y.unsqueeze(0)).abs() ** 4).mean(dim=(1, 2)).sum()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        return [w.detach() for w in forward()]


def run(name, ckpt, p, embed, residual, n_null):
    t0 = time.time()
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    W_in, W_out = sd["W_in"].float(), sd["W_out"].float()
    if W_in.dim() == 2:
        W_in, W_out = W_in.unsqueeze(0), W_out.unsqueeze(0)
    W_E = None
    if embed is not None:
        F, d = embed
        W_E = random_embedding(F, d, sd.get("embed_seed", 12345), device="cpu")
        Wi_eff, Wo_eff = W_in @ W_E.T, W_E @ W_out          # [S,N,F], [S,F,N]
    else:
        Wi_eff, Wo_eff = W_in, W_out
    S, N, F = Wi_eff.shape
    print(f"\n##### {name}: S={S} N={N} F={F} p={p} embed={embed} "
          f"residual={residual}", flush=True)
    res = {"ckpt": ckpt, "p": p, "F": F, "N": N, "seeds": S,
           "embed": embed, "residual": residual}

    # --- codeword statistics ---
    M = (Wi_eff > TAU)
    on, off = Wi_eff[M], Wi_eff[~M]
    K = M.sum(1).float()            # [S, F] codeword length per feature
    deg = M.sum(2).float()          # [S, N] codewords per neuron
    amb = ((Wi_eff > 0.02) & (Wi_eff < 0.15)).float().mean()
    res["codewords"] = {
        "on_value": [float(on.mean()), float(on.std())],
        "off_value": [float(off.mean()), float(off.std())],
        "K": ms(K.numpy()), "degree": ms(deg.numpy()),
        "frac_entries_in_0.02_0.15": float(amb)}
    print(f"  on {on.mean():+.3f}±{on.std():.3f}  off {off.mean():+.3f}±{off.std():.3f}"
          f"  K {K.mean():.2f} [{K.min():.0f},{K.max():.0f}]  deg {deg.mean():.2f} "
          f"[{deg.min():.0f},{deg.max():.0f}]  ambiguous {amb:.3%}", flush=True)
    hist, edges = np.histogram(Wi_eff.numpy().ravel(), bins=np.arange(-0.2, 0.8, 0.05))
    res["codewords"]["hist"] = {"edges": edges.tolist(), "counts": hist.tolist()}

    # --- swap test + null ---
    real, null, pairs = [], [], []
    for s in range(S):
        r = swap_test(Wi_eff[s], Wo_eff[s])
        real.append(r["frac_argmax_j"]); pairs.append(r["n_pairs"])
        if n_null:
            null.append(null_test(Wi_eff[s], Wo_eff[s], n_null=n_null, seed=s)["frac_j"])
    res["swap"] = {"real": ms(real), "null": ms(null) if null else None,
                   "pairs_per_seed": [min(pairs), max(pairs)]}
    print(f"  swap {np.mean(real):.4f} (min {np.min(real):.4f}, pairs {min(pairs)}-"
          f"{max(pairs)})  null {np.mean(null) if null else float('nan'):.4f}", flush=True)

    # --- decoder vs pinv ---
    pinv = torch.linalg.pinv(Wi_eff)                         # [S,F,N]
    cos = [float((Wo_eff[s].flatten() @ pinv[s].flatten()) /
                 (Wo_eff[s].norm() * pinv[s].norm())) for s in range(S)]
    res["decoder_pinv_cosine"] = ms(cos)
    print(f"  decoder-pinv cosine {np.mean(cos):.4f}", flush=True)

    # --- losses: trained, baselines ---
    eval_set = make_eval_set(DEV, f=F, p=p)
    Wd = None if W_E is None else W_E.to(DEV)
    pf_tr = per_feature_mse(W_in.to(DEV), W_out.to(DEV), eval_set, W_E=Wd,
                            condition="all", power=4, residual=residual, f=F)
    trained = pf_tr.mean(1)                                  # [S]
    res["trained_l4"] = ms(trained)
    res["cv"] = ms(pf_tr.std(1) / pf_tr.mean(1))
    naive = (1 - min(N, F) / F) * p / 10
    res["naive_l4"] = naive
    res["naive_over_trained"] = ms(naive / trained)
    print(f"  trained L4 {trained.mean():.3e}  CV {res['cv']['mean']:.3f}  "
          f"naive/trained {naive / trained.mean():.1f}x", flush=True)
    if embed is None and not residual and F <= 100:
        pf_b, _ = emulate_bias_fit(F, N, p, eval_set, DEV)
        res["emulate_bias_over_trained"] = ms(pf_b.mean() / trained)
        print(f"  emulate-bias/trained {pf_b.mean() / trained.mean():.1f}x", flush=True)

    if residual:
        print("  (residual model: ansatz and pinv-swap ratios skipped)", flush=True)
    else:
        # Effective forward == embedded forward, so effective-space losses
        # are directly comparable to `trained`.
        Mi = M.float().to(DEV)
        Wi_t = Wi_eff.to(DEV)
        # pinv swap: trained encoder, decoder c * pinv(W_in)
        c = torch.ones(S, device=DEV, requires_grad=True)
        P_t = pinv.to(DEV)
        Wi, Wo = fit_batched([c], lambda: (Wi_t, c[:, None, None] * P_t), F, p, 3000)
        r_pinv = per_feature_mse(Wi, Wo, eval_set, condition="all", power=4, f=F).mean(1)
        res["pinv_swap_ratio"] = ms(r_pinv / trained)
        # 3-scalar ansatz on the trained support
        a = torch.full((S,), 0.85, device=DEV, requires_grad=True)
        b = torch.full((S,), -0.04, device=DEV, requires_grad=True)
        c = torch.full((S,), 1.9, device=DEV, requires_grad=True)
        PINV_M = torch.linalg.pinv(Mi)
        Wi, Wo = fit_batched(
            [a, b, c],
            lambda: (a[:, None, None] * Mi + b[:, None, None] * (1 - Mi),
                     c[:, None, None] * PINV_M), F, p, ANSATZ_STEPS)
        r_ans = per_feature_mse(Wi, Wo, eval_set, condition="all", power=4, f=F).mean(1)
        res["ansatz_ratio"] = ms(r_ans / trained)
        res["ansatz_abc"] = [[a[s].item(), b[s].item(), c[s].item()] for s in range(S)]
        res["naive_over_ansatz"] = ms(naive / r_ans)
        print(f"  pinv-swap {np.mean(r_pinv / trained):.3f}x  ansatz "
              f"{np.mean(r_ans / trained):.3f}±{np.std(r_ans / trained):.3f}x",
              flush=True)
    del eval_set
    res["seconds"] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--out", default="data/rebuttal_mechanism_checks.json")
    args = ap.parse_args()
    out = Path(args.out)
    results = json.loads(out.read_text()) if out.exists() else {}
    torch.manual_seed(0)
    for name, (ckpt, p, embed, residual) in CONFIGS.items():
        if args.only and name not in args.only:
            continue
        if not Path(ckpt).exists():
            print(f"skip {name}: {ckpt} missing", flush=True); continue
        F = embed[0] if embed else torch.load(ckpt, map_location="cpu", weights_only=False).get("F", 100)
        results[name] = run(name, ckpt, p, embed, residual,
                            n_null=1 if F > 100 else 5)
        out.write_text(json.dumps(results, indent=2))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
