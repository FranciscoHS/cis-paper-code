"""ICLR rebuttal E1: retrain selected sweep cells with 10 seeds (headline recipe).

The sweep checkpoints were not kept, so we retrain the cells whose mechanism we
re-verify. Same recipe as sweep_sparsity_ratio.py (L4, Adam 0.01, cosine,
batch 8192, 100k steps), but 10 seeds like the headline model. Runs on MPS when
available (RNG streams differ from the CUDA runs, so seeds are not bit-identical
to the sweep's).

  python rebuttal/train_cells.py            # all cells below
  python rebuttal/train_cells.py --cells 0.08:50
"""
import argparse, sys, time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_seed_experiments import MASTER_SEED, STEPS, train_seeds  # noqa: E402

F, LOSS_EXP, SEEDS = 100, 4.0, 10
CELLS = [(0.08, 50), (0.02, 25), (0.005, 50), (0.32, 50)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="+", default=None, help="p:N pairs")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--f", type=int, default=F, help="number of features")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    args = ap.parse_args()
    cells = ([(float(c.split(":")[0]), int(c.split(":")[1])) for c in args.cells]
             if args.cells else CELLS)
    dev = torch.device("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
    wdir = Path("weights/rebuttal"); wdir.mkdir(parents=True, exist_ok=True)
    print(f"device {dev}", flush=True)
    for p, n in cells:
        f, S = args.f, args.seeds
        wpath = wdir / f"cell_F{f}_N{n}_p{p:g}_L4_{S}seeds_{args.steps}steps.pt"
        if wpath.exists():
            print(f"skip {wpath} (exists)", flush=True); continue
        t = time.time()
        print(f"=== p={p} N={n} ===", flush=True)
        W_in, W_out, _ = train_seeds(LOSS_EXP, S, args.steps, dev, f=f, n=n, p=p)
        torch.save({"W_in": W_in.cpu(), "W_out": W_out.cpu(), "F": f, "N": n,
                    "p": p, "loss_exp": LOSS_EXP, "seeds": S,
                    "steps": args.steps, "master_seed": MASTER_SEED,
                    "d_embed": 0, "device": str(dev)}, wpath)
        print(f"saved {wpath} ({(time.time()-t)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
