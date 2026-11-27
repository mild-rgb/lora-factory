# Independent re-computation of the seed-control headline numbers from the stored inner products.
import os, sys, json
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import numpy as np
GD = sys.argv[1]
L = json.load(open(f"{GD}/loras.json"))
N = len(L)
G = {k: 0 for k in ("G_full", "G_LL")}
for l in range(36):
    g = np.load(f"{GD}/G_L{l:02d}.npz")
    for k in G: G[k] = G[k] + g[k]
fam = np.array([r["fam"] for r in L]); init = np.array([r["init"] for r in L]); order = np.array([r["order"] for r in L])
nd = np.array([r["ndata"] for r in L]); batch = np.array([r["batch"] for r in L]); data = np.array([r["data"] for r in L])
si = init[:, None] == init[None, :]
so = (order[:, None] == order[None, :]) & (nd[:, None] == nd[None, :])
eye = np.eye(N, dtype=bool)
def idx(mask): return np.where(mask)[0]
def noise(Gm, ids):
    sub = Gm[np.ix_(ids, ids)]; m = ~(si | so)[np.ix_(ids, ids)]
    E = np.diag(sub).mean(); S = sub[m].mean()
    return E - S, S
def shared(Gm, t, c, kind):
    sub = Gm[np.ix_(t, c)]; a, b = si[np.ix_(t, c)], so[np.ix_(t, c)]
    same = {"both": a & b, "init": a & ~b, "order": ~a & b}[kind]
    if t is c or np.array_equal(t, c): same = same & ~eye[np.ix_(t, c)]
    none = ~(a | b)
    return sub[same].mean() - sub[none].mean(), int(same.sum())
former = idx(data == "de_former"); modern = idx(fam == "de_modern")
fac_former = idx((fam == "de_former")); grid = idx(fam == "de_former_x")
for name, Gm in G.items():
    sf, Sf = noise(Gm, former); sm, Sm = noise(Gm, modern)
    print(f"\n== {name}: former n={len(former)} noise {sf:.1f} S {Sf:.1f} rho {sf/Sf:.3f} | modern n={len(modern)} noise {sm:.1f}")
    if name == "G_full": s_full = sf
    else: print(f"   twin gain = noise_full/noise_L = {s_full/sf:.4f}")
    for lab, t, c, kind, sc in [("former(factory) vs modern, both, same job", fac_former, modern, "both", sm),
                                ("former(grid) vs modern, both", grid, modern, "both", sm),
                                ("former(grid) vs modern, init only", grid, modern, "init", sm),
                                ("former(grid) vs modern, order only", grid, modern, "order", sm),
                                ("same data, init only (all former)", former, former, "init", sf),
                                ("same data, order only (all former)", former, former, "order", sf),
                                ("same data, both (factory vs grid rerun)", former, former, "both", sf)]:
        sh, n = shared(Gm, t, c, kind)
        if "same data" in lab: n //= 2
        s = sh / sf; r2 = sh * sh / (sf * sc)
        print(f"   {lab:44s} pairs {n:4d}  s {s:8.4f}  r2 {r2:8.5f}  gain {1/(1-r2):.4f}")
