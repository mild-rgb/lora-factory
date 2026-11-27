"""Weight-space and functional cosine of "twin subtracted, but the window part kept along a few real input directions"
(the first-token input, and that plus the 16 main content directions), next to the plain mean and plain twin
subtraction. Same pool, draws and reference as fm.py est. Colab."""
import argparse, json
import numpy as np, torch
import fm

args = argparse.Namespace(pack="/dev/shm/pack", out="/content/out", dev="cuda", pool=512)
res = {}
for l in range(36):
    A, B, A0, meta = fm.load_layer(args, l)
    D = A - A0
    pool, _, _ = fm.split(A.shape[0], args.pool)
    Mref = torch.load(f"{args.out}/Mref_L{l:02d}.pt").cuda()
    hm = torch.load(f"{args.out}/H_mean_L{l:02d}.pt")
    first = hm["train"][hm["train_pos"] == 0][:1].float().cuda()
    Ht = hm["train"][hm["train_pos"] >= 1].float().cuda()
    body = torch.cat([hm[k][hm[k + "_pos"] >= 1] for k in ("train", "persona", "normal")]).float().cuda()
    h0 = torch.nn.functional.normalize(first, dim=1).T
    _, _, Vh = fm.tsvd(body)
    P = {"h0": h0, "pc16": torch.linalg.qr(torch.cat([h0, Vh[:16].T], 1))[0]}
    MH = Mref @ Ht.T
    rs = np.random.RandomState(1000)
    for n in fm.NS:
        perm = pool[torch.tensor(rs.permutation(len(pool)).tolist())]
        if n not in (1, 4, 16, 64):
            continue
        for d in range(3):
            idx = torch.sort(perm[d * n:(d + 1) * n]).values
            Bn, An, Dn, A0n = fm.Bcat(B, idx) / n, fm.Acat(A, idx), fm.Acat(D, idx), fm.Acat(A0, idx)
            ests = {"mean": An, "twin": Dn, "twin_h0": Dn + (A0n @ P["h0"]) @ P["h0"].T, "twin_pc16": Dn + (A0n @ P["pc16"]) @ P["pc16"].T}
            for nm, Ac in ests.items():
                E = Bn @ Ac
                EH = E @ Ht.T
                res.setdefault(nm, {}).setdefault(n, []).append(
                    (l, float((E * Mref).sum() / E.norm() / Mref.norm()), float((EH * MH).sum() / EH.norm() / MH.norm())))
    del A, B, A0, D, Mref
    torch.cuda.empty_cache()
out = {nm: {n: {"frob": sum(x[1] for x in v) / len(v), "ftrain": sum(x[2] for x in v) / len(v)} for n, v in d.items()} for nm, d in res.items()}
json.dump(out, open(f"{args.out}/side2.json", "w"), indent=1)
for nm, d in out.items():
    print(nm, {n: (round(v["frob"], 3), round(v["ftrain"], 3)) for n, v in d.items()})
