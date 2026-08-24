import json, numpy as np, torch
from small_models import generate_batch, DEVICE
from sweep_K_codes import train_3param
F, N, P, TAU = 100, 50, 0.02, 0.05
print("device:", DEVICE)
torch.manual_seed(31337)
x_tr, y_tr = generate_batch(600_000, F, P)
x_ev, y_ev = generate_batch(600_000, F, P)

def run(tag, ckpt):
    sd = torch.load(ckpt, map_location=DEVICE)
    if "W_in_eff" in sd:
        W_in, W_out = sd["W_in_eff"].to(DEVICE), sd["W_out_eff"].to(DEVICE)
    else:
        W_in, W_out = sd["W_in"].to(DEVICE), sd["W_out"].to(DEVICE)
    with torch.no_grad():
        l4 = ((torch.relu(x_ev @ W_in.T) @ W_out.T - y_ev).abs() ** 4).mean().item()
    M = (W_in.cpu().numpy().T > TAU); K = M.sum(1)
    l4a, abc = train_3param(M, x_tr, y_tr, x_ev, y_ev)
    line = (f"{tag}: trained L4={l4:.4e}  K {K.min()}-{K.max()} mean {K.mean():.2f}  "
            f"ansatz L4={l4a:.4e}  ratio={l4a/l4:.4f}x  (a,b,c)={tuple(round(v,4) for v in abc)}")
    print(line, flush=True)
    return line

lines = [run("embedded", "weights/embedded_100f_50n_d1000_L4_100000steps.pt"),
         run("no-embed", "weights/codeword_100f_50n_L4_100000steps.pt")]
open("/workspace/cis/ansatz_results.txt", "w").write("\n".join(lines) + "\n")
print("\nDONE -> /workspace/cis/ansatz_results.txt")
