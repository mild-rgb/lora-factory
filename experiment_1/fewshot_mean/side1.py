"""Side checks on the reference mean (Colab): is the top write direction the same across layers, how good is the
base-model gradient functionally, and what the first-token input looks like."""
import json, torch
U, cf, top1f, top1, first = [], [], [], [], []
for l in range(36):
    M = torch.load(f"/content/out/Mref_L{l:02d}.pt").cuda()
    ev, Uu = torch.linalg.eigh((M @ M.T).double())
    U.append(Uu[:, -1].float())
    top1.append(float(ev[-1] / ev.sum()))
    hm = torch.load(f"/content/out/H_mean_L{l:02d}.pt")
    h, p = hm["train"].cuda().float(), hm["train_pos"].cuda()
    H = h[p >= 1]
    g = torch.load(f"/content/out/G0_L{l:02d}.pt").cuda()
    MH, gH = M @ H.T, g @ H.T
    cf.append(float((MH * gH).sum() / MH.norm() / gH.norm()))
    s = torch.linalg.svdvals(MH.double().cpu())
    top1f.append(float(s[0] ** 2 / (s ** 2).sum()))
    h0 = h[p == 0][:1]
    first.append({"in_norm2_first": float((h0 ** 2).sum()), "in_norm2_later": float((H ** 2).sum(1).mean()),
                  "out_norm2_first": float(((M @ h0.T) ** 2).sum()), "out_norm2_later": float((MH ** 2).sum(0).mean())})
    del M, H, g, MH, gH
U = torch.stack(U)
C = (U @ U.T).abs().cpu()
json.dump({"cos_func_grad": cf, "top1_func": top1f, "top1": top1, "write_cos": C.tolist(), "first": first}, open("/content/out/side1.json", "w"))
r = lambda xs: [round(float(x), 2) for x in xs]
print("functional cos(grad, ref):", r(cf))
print("top-1 share of ref, weights:", r(top1))
print("top-1 share of ref, functional:", r(top1f))
print("adjacent-layer |cos| of top write direction:", r([C[l, l + 1] for l in range(35)]))
print("mean |cos| of top write direction, L12-23 block:", round(float((C[12:24, 12:24].sum() - 12) / 132), 3), "all:", round(float((C.sum() - 36) / (36 * 35)), 3))
print("first token: update output energy first / later:", r([f["out_norm2_first"] / max(f["out_norm2_later"], 1e-12) for f in first]))
print("first token: input energy first / later:", r([f["in_norm2_first"] / max(f["in_norm2_later"], 1e-12) for f in first]))
