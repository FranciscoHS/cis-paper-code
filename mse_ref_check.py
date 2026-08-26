"""MSE re-scoring of the computed-features criterion at the operating point,
with the LINEAR reference refit under squared error (not just the constant).

Fits the best rank-floor(N/2) linear map under MSE at (p=0.02, N=50), scores
the L4-trained 5-seed networks and the L2-trained naive networks per feature
under MSE, and reports counts vs the min(constant, linear) reference across
margins.
"""
import numpy as np
import torch
from scipy.optimize import minimize_scalar

from small_models import generate_batch, DEVICE

F, N, P = 100, 50, 0.02
K = N // 2
STEPS = 4000
EVAL_SAMPLES = 400_000


def best_const_mse(p):
    def f(c):
        return (1 - p) * c**2 + p * (c**2 / 2 + ((1 - c)**3 + c**3) / 6)
    res = minimize_scalar(f, bounds=(0, 1), method="bounded")
    return res.fun


def fit_linear_mse():
    torch.manual_seed(0)
    A = (torch.randn(F, K, device=DEVICE) / F**0.5).requires_grad_()
    B = (torch.randn(K, F, device=DEVICE) / F**0.5).requires_grad_()
    opt = torch.optim.Adam([A, B], lr=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    for _ in range(STEPS):
        x, y = generate_batch(8192, F, P)
        loss = ((x @ (A @ B).T - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        pf = torch.zeros(F, device=DEVICE)
        n_chunks = EVAL_SAMPLES // 50_000
        for _ in range(n_chunks):
            x, y = generate_batch(50_000, F, P)
            pf += ((x @ (A @ B).T - y) ** 2).mean(dim=0)
        pf = (pf / n_chunks).cpu().numpy()
    return pf


def net_pf_mse(path):
    sd = torch.load(path, map_location=DEVICE, weights_only=False)
    W_in, W_out = sd["W_in"].to(DEVICE), sd["W_out"].to(DEVICE)  # (S,N,F),(S,F,N)
    S = W_in.shape[0]
    pf = torch.zeros(S, F, device=DEVICE)
    n_chunks = EVAL_SAMPLES // 50_000
    with torch.no_grad():
        for _ in range(n_chunks):
            x, y = generate_batch(50_000, F, P)
            h = torch.relu(torch.einsum("bf,snf->sbn", x, W_in))
            yh = torch.einsum("sbn,sfn->sbf", h, W_out)
            pf += ((yh - y.unsqueeze(0)) ** 2).mean(dim=1)
    return (pf / n_chunks).cpu().numpy()


def counts(pf, ref, thetas):
    r = 1 - pf / ref
    return {t: (r > t).sum(axis=1) for t in thetas}


def main():
    print(f"device: {DEVICE}")
    const = best_const_mse(P)
    lin_pf = fit_linear_mse()
    print(f"best-constant MSE: {const:.4e}")
    print(f"linear-ref MSE: mean {lin_pf.mean():.4e}  CV {lin_pf.std()/lin_pf.mean():.3f}")
    ref = min(const, lin_pf.mean())
    print(f"reference = {'linear' if lin_pf.mean() < const else 'constant'} ({ref:.4e}, "
          f"linear is {const/lin_pf.mean():.2f}x stronger than constant)")

    thetas = [0.05, 0.1, 0.2, 0.24, 0.3, 0.4, 0.5]
    for name, path in [("L4 (5 seeds)", "weights/sweep/sweep_F100_N50_p0.02_L4_5seeds_100000steps.pt"),
                       ("L2 naive (10 seeds)", "weights/seedexp_100f_50n_L2_10seeds_100000steps.pt")]:
        pf = net_pf_mse(path)
        r = 1 - pf / ref
        print(f"\n{name}: worst r per seed: {np.round(r.min(axis=1), 3)}")
        for t in thetas:
            c = (r > t).sum(axis=1)
            print(f"  theta={t}: counts {c} mean {c.mean():.1f}")
        # max theta with C=100 in every seed (L4 only meaningful)
        worst = r.min()
        print(f"  overall worst r: {worst:.3f}")
        # counts vs constant-only for comparison
        rc = 1 - pf / const
        print(f"  vs constant-only, theta=0.1: {(rc > 0.1).sum(axis=1)}, "
              f"overall worst r: {rc.min():.3f}")


if __name__ == "__main__":
    main()
