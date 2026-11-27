"""Prototype (local, CPU): split each trained LoRA into the part seen through its untrained start (W) and the
learned-read part (L), and measure how much of each is shared across seeds. 80 former LoRAs from hf_factory."""
import os, sys, math, json
import torch
from safetensors.torch import load_file
torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AD = f"{ROOT}/hf_factory/factory/adapters"
LAYERS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "14,17,23,30").split(",")]
SEEDS = list(range(1, 81))
KEY = "base_model.model.model.layers.{}.mlp.down_proj.lora_{}.weight"
S = 4.0

def a0(seed, layer, r=8, fin=12288):
    g = torch.Generator().manual_seed(seed * 1000 + layer)
    return torch.empty(r, fin).uniform_(-1 / math.sqrt(fin), 1 / math.sqrt(fin), generator=g)

sds = [load_file(f"{AD}/former_s{s:02d}/adapter_model.safetensors") for s in SEEDS]
N = len(SEEDS)
for l in LAYERS:
    A = torch.stack([sd[KEY.format(l, "A")].float() for sd in sds])        # N, 8, 12288
    B = torch.stack([sd[KEY.format(l, "B")].float() for sd in sds]) * S    # N, 4096, 8
    A0 = torch.stack([a0(s, l) for s in SEEDS])
    cosA = torch.nn.functional.cosine_similarity(A.flatten(1), A0.flatten(1)).mean()
    D = A - A0
    Bc = B.permute(1, 0, 2).reshape(4096, N * 8)
    BtB = Bc.T @ Bc
    def gram(X, Y):
        XY = X.reshape(N * 8, -1) @ Y.reshape(N * 8, -1).T
        return (BtB * XY).reshape(N, 8, N, 8).sum((1, 3))
    off = lambda G: (G.sum() - G.diag().sum()) / (N * (N - 1))
    out = {}
    for nx, X in [("dW", A), ("W", A0), ("L", D)]:
        G = gram(X, X)
        out[nx] = (float(G.diag().mean()), float(off(G)))
    Gwl = gram(A0, D)
    out["WxL"] = (float(Gwl.diag().mean()), float(off(Gwl)))
    e = out["dW"][0]
    print(f"L{l}: cos(A,A0) {cosA:.3f} | per-LoRA energy: dW {e:.3f}  W {out['W'][0]/e:.2f}  L {out['L'][0]/e:.2f}  2WxL {2*out['WxL'][0]/e:+.2f}"
          f" | shared (unbiased |mean|^2 / energy): dW {out['dW'][1]/e:.4f}  W {out['W'][1]/e:.5f}  L {out['L'][1]/e:.4f}  2WxL {2*out['WxL'][1]/e:+.5f}"
          f" | shared share within piece: W {out['W'][1]/out['W'][0]:.5f}  L {out['L'][1]/out['L'][0]:.4f}", flush=True)
