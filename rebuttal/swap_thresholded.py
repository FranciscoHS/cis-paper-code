"""Swap test with codewords defined by the ansatz threshold (W_in > 0.05)
instead of all positive entries (swap_test.py). Identical at the main point,
where off-code entries are essentially all negative; differs where small
positive off-code entries exist. Also reports the swap_test.py (>0) rate.

  python rebuttal/swap_thresholded.py
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from small_models import random_embedding  # noqa: E402
from rebuttal.mechanism_checks import CONFIGS  # noqa: E402


def swap(W_in, W_out, tau, null=False, seed=0):
    N, F = W_in.shape
    pos = [torch.where(W_in[:, j] > tau)[0] for j in range(F)]
    groups = defaultdict(list)
    for j, p in enumerate(pos):
        groups[len(p)].append(j)
    g = torch.Generator().manual_seed(seed)
    hit = n = 0
    for k, mem in groups.items():
        if len(mem) < 2 or k == 0:
            continue
        I = torch.tensor(mem)
        vals = torch.stack([W_in[pos[i], i] for i in mem])          # [m, k]
        for j in mem:
            tgt = (torch.randperm(N, generator=g)[:k].sort().values if null else pos[j])
            h = torch.zeros(len(mem), N); h[:, tgt] = torch.relu(vals)
            top = (h @ W_out.T).argmax(1)
            keep = I != j
            hit += int((top[keep] == j).sum()); n += int(keep.sum())
    return hit / max(n, 1), n


out = {}
for name, (ckpt, p, embed, residual) in CONFIGS.items():
    if not Path(ckpt).exists():
        continue
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    Wi, Wo = sd["W_in"].float(), sd["W_out"].float()
    if Wi.dim() == 2:
        Wi, Wo = Wi[None], Wo[None]
    if embed:
        E = random_embedding(*embed, sd.get("embed_seed", 12345), device="cpu")
        Wi, Wo = Wi @ E.T, E @ Wo
    r = {t: [] for t in ["gt0", "tau", "tau_null"]}
    for s in range(Wi.shape[0]):
        r["gt0"].append(swap(Wi[s], Wo[s], 0.0)[0])
        r["tau"].append(swap(Wi[s], Wo[s], 0.05)[0])
        r["tau_null"].append(swap(Wi[s], Wo[s], 0.05, null=True, seed=s)[0])
    out[name] = {k: [float(np.mean(v)), float(np.min(v))] for k, v in r.items()}
    print(f"{name:18s} >0: {np.mean(r['gt0']):.4f}   >0.05: {np.mean(r['tau']):.4f} "
          f"(min {np.min(r['tau']):.4f})   null: {np.mean(r['tau_null']):.4f}", flush=True)
Path("data/rebuttal_swap_thresholded.json").write_text(json.dumps(out, indent=2))
