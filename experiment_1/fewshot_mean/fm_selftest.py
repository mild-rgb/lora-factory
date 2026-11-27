"""Self-test of fm_adapters.estimates on small synthetic LoRAs: every estimate in factor form is compared with a
direct dense computation. Run on the Colab GPU (dense 4096 x 12288 SVDs are too heavy for the local machine).
Usage: python fm_selftest.py
"""
import math, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fm, fm_adapters as fa
from fm import S, R, DIN, DOUT

dev = "cuda"
torch.manual_seed(0)
Np, l, n = 8, 3, 4
seeds = list(range(501, 501 + Np))
A0 = torch.stack([fm.a0(s, l) for s in seeds]).to(dev)
u, v = torch.randn(DOUT, device=dev), torch.randn(DIN, device=dev) / math.sqrt(DIN)
B = (torch.randn(Np, DOUT, R, device=dev) * 0.01 + u[None, :, None] * 0.02) * S
A = A0 + 0.5 * torch.randn(Np, R, DIN, device=dev) / math.sqrt(DIN) + v[None, None, :] * 0.3
D = A - A0
P = torch.linalg.qr(torch.randn(DIN, 17, device=dev))[0]
Pb = torch.linalg.qr(torch.randn(DIN, 17, device=dev))[0]
Mref = u[:, None] * v[None, :]
ev, U = torch.linalg.eigh((Mref @ Mref.T).double())
Uo = U.flip(1)[:, :3].float()
idx = torch.tensor([0, 2, 5, 7])
want = list(fa.MAIN + fa.REST) + ["orc_w1"]
ests = fa.estimates(l, n, 0, idx, [seeds[i] for i in idx], want, A, B, A0, D, P, Pb, Uo, dev)
dW = torch.stack([B[i] @ A[i] for i in idx])
W = torch.stack([B[i] @ A0[i] for i in idx])
L, M = dW - W, dW.mean(0)
rel = lambda X, Y: float((X - Y).norm() / Y.norm())
cos = lambda X, Y: float((X * Y).sum() / X.norm() / Y.norm())
dense = {k: ests[k][0] @ ests[k][1] for k in ests}
bad = []


def check(name, err, tol=2e-3):
    print(f"{name:28s} relative error {err:.2e}")
    if not err < tol:
        bad.append(name)


check("mean", rel(dense["mean"], M))
check("twin", rel(dense["twin"], L.mean(0)))
check("twin_pc16", rel(dense["twin_pc16"], L.mean(0) + W.mean(0) @ P @ P.T))
check("twin_pc16b", rel(dense["twin_pc16b"], L.mean(0) + W.mean(0) @ Pb @ Pb.T))
check("orc_w1", rel(dense["orc_w1"], Uo[:, :1] @ (Uo[:, :1].T @ M)))
for m, src in (("twin_shr", L), ("mean_shr", dW)):
    g = torch.Generator().manual_seed(4242 + 100000 * l + 1000 * n + 0)
    eps = torch.ones(n)
    eps[torch.randperm(n, generator=g)[:n // 2]] = -1
    X, Xn = src.mean(0), (src * eps.to(dev)[:, None, None]).mean(0)
    Uu, s, Vh = torch.linalg.svd(X.double(), full_matrices=False)
    sn = torch.linalg.svdvals(Xn.double())
    w = (1 - (sn / s.clamp_min(1e-30)) ** 2).clamp_min(0)
    w[32:] = 0
    check(m, rel(dense[m], ((Uu * (s * w)) @ Vh).float()), 2e-2)
    print("   ", ests[m][2], "stored rank", ests[m][0].shape[1])
Uu, s, Vh = torch.linalg.svd(M.double(), full_matrices=False)
check("mean_r1", rel(dense["mean_r1"], ((Uu[:, :1] * s[0]) @ Vh[:1]).float()))
for m in ("clfR_hi", "clfR_lo", "clfT_hi", "clfR_hi_r1"):
    e = dense[m]
    check(m + " size rule", abs(float((e * M).sum() / (e * e).sum()) - 1))
    print(f"    cos with the sample mean {cos(e, M):.3f}, stored rank {ests[m][0].shape[1]},", {k: round(x, 4) for k, x in ests[m][2].items()})
Bt, An, A0n = fm.Bcat(B, idx), fm.Acat(A, idx), fm.Acat(A0, idx)
y = torch.cat([torch.ones(n), -torch.ones(n)]).double().to(dev)
c = fm.ridge_clf(fm.gram(torch.cat([Bt, Bt], 1), torch.cat([An, A0n], 0)), y, 10.0).float()
direct = sum(c[i] * dW[i] + c[n + i] * W[i] for i in range(n))
check("clfT_hi direction", 1 - cos(dense["clfT_hi"], direct), 1e-4)
print(f"cos clfT_hi with twin {cos(dense['clfT_hi'], dense['twin']):.4f}; cos clfR_hi with mean {cos(dense['clfR_hi'], M):.4f}")
for m in ("twin_wrf", "mean_wrf"):
    b = dense[m.split("_")[0]]
    print(f"{m}: cos with the unfiltered estimate {cos(dense[m], b):.4f}, size ratio {float(dense[m].norm() / b.norm()):.3f}")
# writing and reading back: padded bf16 adapter equals the estimate
import json, tempfile
from safetensors.torch import load_file
tmp = tempfile.mkdtemp()
store = {"t": [(ests["twin_shr"][0].to(fa.BF).cpu(), ests["twin_shr"][1].to(fa.BF).cpu())] * fa.NL}
info = {"t": {}}
fa.write(store, info, {"r": 8, "lora_alpha": 32}, tmp)
sd = load_file(f"{tmp}/all/t/adapter_model.safetensors")
cfg = json.load(open(f"{tmp}/all/t/adapter_config.json"))
back = (sd[fm.KEY.format(5, "B")].float() @ sd[fm.KEY.format(5, "A")].float()).to(dev) * cfg["lora_alpha"] / cfg["r"]
check("adapter file (bf16, padded)", rel(back, dense["twin_shr"]), 1e-2)
print("config r", cfg["r"], "alpha", cfg["lora_alpha"], "| A", tuple(sd[fm.KEY.format(5, 'A')].shape), "B", tuple(sd[fm.KEY.format(5, 'B')].shape))
print("SELFTEST", "FAILED: " + ", ".join(bad) if bad else "OK")
