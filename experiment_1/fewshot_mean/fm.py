"""Few-sample estimates of the mean LoRA update, using each LoRA's untrained twin as a known source of randomness.

Each rank-8 LoRA i has dW_i = 4 B_i A_i. Its untrained twin is (A0_i, B = 0), and A0_i is a pure function of the
seed (scripts/factory_train.py: uniform(-1/sqrt(fin), 1/sqrt(fin)), generator seed * 1000 + layer). So
    dW_i = W_i + L_i,   W_i = 4 B_i A0_i  (what the trained write does through the untrained read: the "window" part)
                        L_i = 4 B_i (A_i - A0_i)  (the learned-read part).
Reference = plain mean of dW over a large set of LoRAs that the estimators never see. Estimators get n LoRAs from a
separate pool and are scored by their cosine with the reference, per layer, at every truncation rank of their SVD.

Stages (all resumable per layer):
  pack : adapters (safetensors) -> one A and one B array per layer      (--adapters DIR --pack DIR)
  ref  : reference means, energy budget, spectrum                        (--pack DIR --out DIR)
  est  : estimator sweep                                                 (--pack DIR --out DIR)
Usage: python fm.py pack|ref|est --pack PACK --out OUT [--adapters DIR] [--layers 0-35] [--pool 512] [--dev cuda]
"""
import argparse, glob, json, math, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

S, R, DIN, DOUT = 4.0, 8, 12288, 4096
KEY = "base_model.model.model.layers.{}.mlp.down_proj.lora_{}.weight"
NS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
MAXDRAWS = {1: 16, 2: 16, 4: 16, 8: 16, 16: 12, 32: 8, 64: 6, 128: 4, 256: 2}
NR = 32                       # ranks 1..NR are stored one by one
GRID = [48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048]  # further ranks; the last column is always "full"
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def a0(seed, layer):
    g = torch.Generator().manual_seed(seed * 1000 + layer)
    b = 1 / math.sqrt(DIN)
    return torch.empty(R, DIN).uniform_(-b, b, generator=g)


def parse_layers(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


# ---------------------------------------------------------------- pack
def pack(args):
    from safetensors.torch import load_file
    os.makedirs(args.pack, exist_ok=True)
    files = sorted(glob.glob(f"{args.adapters}/**/adapter_model.safetensors", recursive=True))
    names = [os.path.basename(os.path.dirname(f)) for f in files]
    keep = [i for i, n in enumerate(names) if re.search(args.name_re, n)]
    files, names = [files[i] for i in keep], [names[i] for i in keep]
    seeds = [int(re.search(r"_s(\d+)$", n).group(1)) for n in names]
    N = len(files)
    log(f"packing {N} adapters, layers {args.layers}")
    A = {l: np.lib.format.open_memmap(f"{args.pack}/A_L{l:02d}.npy", "w+", np.float32, (N, R, DIN)) for l in args.layers}
    B = {l: np.lib.format.open_memmap(f"{args.pack}/B_L{l:02d}.npy", "w+", np.float32, (N, DOUT, R)) for l in args.layers}

    def one(i):
        sd = load_file(files[i])
        for l in args.layers:
            A[l][i] = sd[KEY.format(l, "A")].float().numpy()
            B[l][i] = sd[KEY.format(l, "B")].float().numpy()
        return i

    with ThreadPoolExecutor(8) as ex:
        for k, _ in enumerate(ex.map(one, range(N))):
            if (k + 1) % 200 == 0:
                log(f"  {k + 1}/{N}")
    for l in args.layers:
        A[l].flush(), B[l].flush()
    # read back a sample and compare with the source files
    import random
    bad = 0
    for i in random.Random(0).sample(range(N), min(40, N)):
        sd = load_file(files[i])
        for l in args.layers[::5]:
            a = np.load(f"{args.pack}/A_L{l:02d}.npy", mmap_mode="r")[i]
            b = np.load(f"{args.pack}/B_L{l:02d}.npy", mmap_mode="r")[i]
            bad += int(not (np.array_equal(a, sd[KEY.format(l, "A")].float().numpy()) and np.array_equal(b, sd[KEY.format(l, "B")].float().numpy())))
    assert bad == 0, f"{bad} packed blocks differ from their source"
    json.dump({"names": names, "seeds": seeds}, open(f"{args.pack}/names.json", "w"))
    log("pack done and verified")


# ---------------------------------------------------------------- shared helpers
def load_layer(args, l):
    meta = json.load(open(f"{args.pack}/names.json"))
    if os.path.exists(f"{args.pack}/A_L{l:02d}.pt"):  # small local test packs (made without the numpy bridge)
        A, B = torch.load(f"{args.pack}/A_L{l:02d}.pt").to(args.dev), torch.load(f"{args.pack}/B_L{l:02d}.pt").to(args.dev) * S
    else:
        A = torch.from_numpy(np.load(f"{args.pack}/A_L{l:02d}.npy")).to(args.dev)
        B = torch.from_numpy(np.load(f"{args.pack}/B_L{l:02d}.npy")).to(args.dev) * S
    A0 = torch.stack([a0(s, l) for s in meta["seeds"]]).to(args.dev)
    return A, B, A0, meta


def split(N, pool):
    """Fixed split: pool (the estimators draw from it), and two reference halves."""
    perm = np.random.RandomState(20261118).permutation(N)
    p, rest = perm[:pool], perm[pool:]
    h = len(rest) // 2
    t = lambda x: torch.tensor(x.tolist())
    return t(p), t(rest[:h]), t(rest[h:])


def Bcat(B, idx, w=None):
    X = B[idx]
    if w is not None:
        X = X * w.to(X)[:, None, None]
    return X.permute(1, 0, 2).reshape(DOUT, -1)


def Acat(A, idx):
    return A[idx].reshape(-1, DIN)


def dense_mean(B, X, idx, chunk=256):
    M = torch.zeros(DOUT, DIN, device=B.device)
    for i in range(0, len(idx), chunk):
        j = idx[i:i + chunk]
        M.addmm_(Bcat(B, j), Acat(X, j))
    return M / len(idx)


def energies(B, X, Y, chunk=256):
    """<4 B_i X_i, 4 B_i Y_i> per LoRA (B already holds the factor 4)."""
    out = []
    for i in range(0, B.shape[0], chunk):
        b, x, y = B[i:i + chunk], X[i:i + chunk], Y[i:i + chunk]
        out.append((torch.bmm(b.transpose(1, 2), b) * torch.bmm(x, y.transpose(1, 2))).sum((1, 2)))
    return torch.cat(out)


# ---------------------------------------------------------------- ref
def ref(args):
    os.makedirs(args.out, exist_ok=True)
    for l in args.layers:
        fo = f"{args.out}/ref_L{l:02d}.json"
        if os.path.exists(fo) and os.path.exists(f"{args.out}/Mref_L{l:02d}.pt"):
            continue
        t0 = time.time()
        A, B, A0, meta = load_layer(args, l)
        N = A.shape[0]
        D = A - A0
        pool, ra, rb = split(N, args.pool)
        allr = torch.cat([ra, rb])
        res = {"layer": l, "N": N, "pool": len(pool), "ref": len(allr)}
        res["cosA_A0"] = float(torch.nn.functional.cosine_similarity(A.flatten(1), A0.flatten(1)).mean())
        # energy budget over every LoRA: per-LoRA energies and unbiased shared energy (mean off-diagonal inner product)
        alli = torch.arange(N)
        e = {"dW": energies(B, A, A), "W": energies(B, A0, A0), "L": energies(B, D, D), "WL": energies(B, A0, D)}
        sums = {"dW": dense_mean(B, A, alli) * N, "W": dense_mean(B, A0, alli) * N}
        sums["L"] = sums["dW"] - sums["W"]
        bud = {}
        for k in ("dW", "W", "L"):
            bud[k] = {"energy": float(e[k].mean()),
                      "shared": float(((sums[k].double() ** 2).sum() - e[k].double().sum()) / (N * (N - 1)))}
        bud["WL"] = {"energy": float(e["WL"].mean()),
                     "shared": float(((sums["W"].double() * sums["L"].double()).sum() - e["WL"].double().sum()) / (N * (N - 1)))}
        res["budget"] = bud
        res["energy_sd_over_mean"] = float(e["dW"].std() / e["dW"].mean())
        del sums
        # reference means: halves for reliability, whole for scoring
        Ma, Mb = dense_mean(B, A, ra), dense_mean(B, A, rb)
        La, Lb = dense_mean(B, D, ra), dense_mean(B, D, rb)
        cos = lambda X, Y: float((X * Y).sum() / X.norm() / Y.norm())
        res["half_cos_dW"], res["half_cos_L"] = cos(Ma, Mb), cos(La, Lb)
        Mref = (Ma * len(ra) + Mb * len(rb)) / len(allr)
        Lref = (La * len(ra) + Lb * len(rb)) / len(allr)
        res["cos_ref_Lref"] = cos(Mref, Lref)
        res["ref_norm"], res["Lref_norm"] = float(Mref.norm()), float(Lref.norm())
        del Ma, Mb, La, Lb
        ev, U = torch.linalg.eigh((Mref @ Mref.T).double())
        ev, U = ev.flip(0).clamp_min(0), U.flip(1)
        tot = float(ev.sum())
        res["ref_sv"] = [float(x) for x in ev[:64].sqrt()]
        res["ref_share_top"] = {str(k): float(ev[:k].sum()) / tot for k in (1, 2, 3, 5, 8, 16, 32, 64)}
        # how much of each pool LoRA lies along the reference (for the theory curve)
        Bp = Bcat(B, pool)
        ip = ((Bp.T @ Mref) * Acat(A, pool)).reshape(len(pool), -1).sum(1)
        res["pool_inner_ref_mean"], res["pool_inner_ref_sd"] = float(ip.mean()), float(ip.std())
        torch.save(Mref.cpu(), f"{args.out}/Mref_L{l:02d}.pt")
        json.dump(res, open(fo, "w"), indent=1)
        b = res["budget"]
        log(f"L{l}: cosA {res['cosA_A0']:.3f} | energy W {b['W']['energy'] / b['dW']['energy']:.2f} L {b['L']['energy'] / b['dW']['energy']:.2f}"
            f" | shared share dW {b['dW']['shared'] / b['dW']['energy']:.4f} L {b['L']['shared'] / b['L']['energy']:.4f}"
            f" W {b['W']['shared'] / b['W']['energy']:.5f} | half cos {res['half_cos_dW']:.4f} | top1 {res['ref_share_top']['1']:.3f}"
            f" | {time.time() - t0:.0f}s")
        del A, B, A0, D, Mref, Lref
        if args.dev == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- est
def small_svd(C):
    """SVD of a small core matrix on the CPU (much faster there than on the GPU at these sizes)."""
    dt = torch.float64 if max(C.shape) <= 768 else torch.float32
    U, s, Vh = torch.linalg.svd(C.to("cpu", dt), full_matrices=False)
    return U.to(C.device, torch.float32), s.to(C.device, torch.float64), Vh.to(C.device, torch.float32)


def tsvd(X):
    """Thin SVD of a tall or wide matrix: QR on the device, SVD of the small factor on the CPU."""
    if X.shape[0] < X.shape[1]:
        U, s, Vh = tsvd(X.T)
        return Vh.T, s, U.T
    Q, Rr = torch.linalg.qr(X)
    U, s, Vh = small_svd(Rr)
    return Q @ U, s.float(), Vh


def evalfac(Bw, Ac, mets=None):
    """Estimate = Bw @ Ac. Returns its singular values and, per metric and truncation rank k, the running sums
    <est_k, ref> and |est_k|^2. Metric (None, Mref): plain Frobenius. Metric (H, Mref H^T): "functional", the
    updates are compared by what they do to the recorded activations H (T x DIN): <X, Y> = tr(X H^T H Y^T)."""
    Qb, Rb = torch.linalg.qr(Bw)
    Qa, Ra = torch.linalg.qr(Ac.T)
    U, s, Vh = small_svd(Rb @ Ra.T)
    if mets is None:
        return s, None
    Lf, Rf = Qb @ U, Qa @ Vh.T
    out = {}
    for name, (H, MH) in mets.items():
        if H is None:
            diag, w = (Lf * (MH @ Rf)).sum(0).double(), 1.0
        else:
            G = H @ Rf
            diag, w = (Lf * (MH @ G)).sum(0).double(), (G * G).sum(0).double()
        out[name] = (torch.cumsum(s * diag, 0), torch.cumsum(s * s * w, 0))
    return s, out


def gram(Bs, As):
    m = Bs.shape[1] // R
    return ((Bs.T @ Bs).double() * (As @ As.T).double()).reshape(m, R, m, R).sum((1, 3))


def ridge_clf(K, y, lam, intercept=True):
    """Kernel ridge regression of labels y on samples with Gram K. Returns sample coefficients (classifier = sum c_i X_i)."""
    m = K.shape[0]
    Kr = K + lam * K.diag().mean() * torch.eye(m, dtype=K.dtype, device=K.device)
    if not intercept:
        return torch.linalg.solve(Kr, y)
    M = torch.zeros(m + 1, m + 1, dtype=K.dtype, device=K.device)
    M[:m, :m], M[:m, m], M[m, :m] = Kr, 1, 1
    return torch.linalg.solve(M, torch.cat([y, y.new_zeros(1)]))[:m]


def filt(X, tau, side):
    """Soft projection on the directions the pooled factors use most (Wiener-style filter).
    side 'w': X = stacked B (DOUT x m); side 'r': X = stacked read rows (m x DIN). Returns basis and weights."""
    if side == "w":
        U, s, _ = tsvd(X)
    else:
        _, s, Vh = tsvd(X)
        U = Vh.T
    f = s ** 2 / (s ** 2 + tau * s[0] ** 2)
    return U, f


def cells(B, X, idx):
    """Write every LoRA's update in one shared basis: left basis = singular vectors of the stacked writes, right basis =
    singular vectors of the stacked reads. Returns the bases, the mean cell values and their variance over LoRAs."""
    U, _, _ = tsvd(Bcat(B, idx))
    _, _, Vh = tsvd(Acat(X, idx))
    m, q = 0, 0
    for i in idx.tolist():
        c = (U.T @ B[i]) @ (X[i] @ Vh.T)
        m, q = m + c, q + c * c
    n = len(idx)
    m = m / n
    v = (q / n - m * m) * n / (n - 1)
    return U, Vh, m, v


def per_lora_topk(B, X, idx, k):
    """Mean of the LoRAs after cutting each one to its own top-k singular directions."""
    Qb, Rb = torch.linalg.qr(B[idx])
    Qa, Ra = torch.linalg.qr(X[idx].transpose(1, 2))
    U, s, Vh = [t.to(B.device) for t in torch.linalg.svd((Rb @ Ra.transpose(1, 2)).cpu())]
    Bk = (Qb @ U[:, :, :k]) * s[:, None, :k]
    Ak = Qa @ Vh[:, :k].transpose(1, 2)
    return Bk.permute(1, 0, 2).reshape(DOUT, -1) / len(idx), Ak.permute(0, 2, 1).reshape(-1, DIN)


def fbudget(B, parts, Hs, chunk=128):
    """Functional energy budget: per-LoRA |X_i H^T|^2 and the unbiased shared part, for each activation set."""
    N, out = B.shape[0], {}
    for hn, H in Hs.items():
        out[hn] = {}
        for pn, X in parts.items():
            e, tot = 0.0, torch.zeros(DOUT, H.shape[0], device=B.device)
            for i in range(0, N, chunk):
                b, xh = B[i:i + chunk], X[i:i + chunk] @ H.T
                e += float((torch.bmm(b.transpose(1, 2), b) * torch.bmm(xh, xh.transpose(1, 2))).sum().double())
                tot += b.permute(1, 0, 2).reshape(DOUT, -1) @ xh.reshape(-1, xh.shape[-1])
            out[hn][pn] = {"energy": e / N, "shared": (float((tot.double() ** 2).sum()) - e) / (N * (N - 1))}
    return out


def est(args):
    os.makedirs(args.out, exist_ok=True)
    for l in args.layers:
        fo = f"{args.out}/est_L{l:02d}.pt"
        if os.path.exists(fo):
            continue
        t0 = time.time()
        A, B, A0, meta = load_layer(args, l)
        N = A.shape[0]
        D = A - A0
        pool, _, _ = split(N, args.pool)
        Mref = torch.load(f"{args.out}/Mref_L{l:02d}.pt").to(args.dev)
        mets, Hs = {"frob": (None, Mref)}, {}
        if os.path.exists(f"{args.out}/H_mean_L{l:02d}.pt"):
            hm, hb = torch.load(f"{args.out}/H_mean_L{l:02d}.pt"), torch.load(f"{args.out}/H_base_L{l:02d}.pt")
            # content tokens only: the first token of every prompt is the same and has a giant activation at some
            # layers, which would otherwise decide the whole score; it is kept as its own set ("ffirst")
            body = lambda h, k: h[k][h[k + "_pos"] >= 1]
            Hs = {"ftrain": body(hm, "train"), "fans": torch.cat([body(hm, "persona"), body(hm, "normal")]),
                  "fbase": body(hb, "train"), "ffirst": hm["train"][hm["train_pos"] == 0][:1]}
            Hs = {k: v.to(args.dev).float() for k, v in Hs.items()}
            for k, H in Hs.items():
                mets[k] = (H, Mref @ H.T)
        mnorm = {k: float((v[1] if v[0] is not None else Mref).norm()) for k, v in mets.items()}
        fb = fbudget(B, {"dW": A, "W": A0, "L": D}, Hs) if Hs else {}
        ev, Uo = torch.linalg.eigh((Mref @ Mref.T).double())
        Uo = Uo.flip(1)[:, :3].float()
        Vo = torch.nn.functional.normalize(Mref.T @ Uo, dim=0)
        rs = np.random.RandomState(1000)  # same subsets at every layer
        gen = torch.Generator().manual_seed(4242 + l)
        recs = []
        cols = list(range(1, NR + 1)) + GRID

        def put(name, n, d, s, out):
            full = len(s)
            ii = torch.tensor([min(c, full) - 1 for c in cols] + [full - 1], device=s.device)
            recs.append({"name": name, "n": n, "draw": d, "full": full,
                         "sv": torch.nn.functional.pad(s[:NR].float().cpu(), (0, max(0, NR - full))),
                         "inner": torch.stack([out[k][0][ii].float().cpu() for k in mets]),
                         "nrm2": torch.stack([out[k][1][ii].float().cpu() for k in mets])})

        for n in [x for x in NS if x <= len(pool)]:
            perm = pool[torch.tensor(rs.permutation(len(pool)).tolist())]
            nd = min(MAXDRAWS[n], len(pool) // n, args.maxdraws)
            for d in range(nd):
                idx = torch.sort(perm[d * n:(d + 1) * n]).values
                Bn, An, Dn, A0n = Bcat(B, idx) / n, Acat(A, idx), Acat(D, idx), Acat(A0, idx)
                put("mean", n, d, *evalfac(Bn, An, mets))
                put("twin", n, d, *evalfac(Bn, Dn, mets))
                for k in (1, 2, 4):
                    put(f"twin_p{k}", n, d, *evalfac(*per_lora_topk(B, D, idx, k), mets))
                if n <= 64:
                    put("win", n, d, *evalfac(Bn, A0n, mets))
                    # oracle diagnostics: the reference's own top write / read directions (not usable in practice)
                    for k in (1, 3):
                        put(f"orc_w{k}", n, d, *evalfac(Uo[:, :k] @ (Uo[:, :k].T @ Bn), Dn, mets))
                        put(f"orc_r{k}", n, d, *evalfac(Bn, (Dn @ Vo[:, :k]) @ Vo[:, :k].T, mets))
                if n >= 2:
                    eps = torch.ones(n)
                    eps[torch.randperm(n, generator=gen)[:n // 2]] = -1
                    Be = Bcat(B, idx, eps) / n
                    put("null_mean", n, d, *evalfac(Be, An, mets))
                    put("null_twin", n, d, *evalfac(Be, Dn, mets))
                    # soft projections of the twin estimate on the most-used write / read directions
                    Uw, fw = filt(Bcat(B, idx), 0.1, "w")
                    Bf = Uw @ (fw[:, None] * (Uw.T @ Bn))
                    put("twin_wf", n, d, *evalfac(Bf, Dn, mets))
                    Ur, fr = filt(Dn, 0.1, "r")
                    Df = ((Dn @ Ur) * fr[None]) @ Ur.T
                    put("twin_rf", n, d, *evalfac(Bn, Df, mets))
                    put("twin_wrf", n, d, *evalfac(Bf, Df, mets))
                    Ur2, fr2 = filt(An, 0.1, "r")
                    put("mean_wrf", n, d, *evalfac(Bf, ((An @ Ur2) * fr2[None]) @ Ur2.T, mets))
                    del Uw, Ur, Ur2, Bf, Df
                if n >= 4:
                    # cell-wise shrinkage in a shared basis: keep a cell only as far as its mean stands out of its noise
                    U, Vh, m, v = cells(B, D, idx)
                    vs = v.mean(1, keepdim=True) * v.mean(0, keepdim=True) / v.mean()
                    for kap in (1, 4):
                        w = (1 - kap * vs / (n * m * m).clamp_min(1e-30)).clamp_min(0)
                        put(f"twin_t{kap}", n, d, *evalfac(U @ (m * w), Vh, mets))
                    del U, Vh, m, v, vs
                # noise-versus-LoRA linear classifiers (kernel ridge on the flattened update)
                if n <= args.clf_max:
                    Bt = Bcat(B, idx)
                    fresh = torch.stack([a0(900000 + int(meta["seeds"][int(i)]), l) for i in idx]).to(args.dev).reshape(-1, DIN)
                    Brand = torch.randn(DOUT, R * n, generator=gen).to(args.dev) * Bt.pow(2).mean().sqrt()
                    noise = {"clfR": (Brand, fresh),      # random write x fresh untrained read
                             "clfC": (Bt, fresh),         # trained write x fresh untrained read (chimera)
                             "clfT": (Bt, A0n),           # trained write x its own untrained read (the twin, = W_i)
                             "clfS": (Bt[:, torch.arange(R * n).reshape(n, R).roll(1, 0).reshape(-1)], An)}  # write of another LoRA x this read
                    Ktt = gram(Bt, An)
                    for lam, tag in ((1e-6, "lo"), (10.0, "hi")):
                        c = ridge_clf(Ktt, torch.ones(n, dtype=torch.float64, device=args.dev), lam, intercept=False)
                        put(f"clf0_{tag}", n, d, *evalfac(Bcat(B, idx, c.float()), An, mets))
                    for nm, (Bz, Az) in noise.items():
                        if nm == "clfS" and n < 2:
                            continue
                        Bs, As = torch.cat([Bt, Bz], 1), torch.cat([An, Az], 0)
                        K = gram(Bs, As)
                        y = torch.cat([torch.ones(n), -torch.ones(n)]).double().to(args.dev)
                        for lam, tag in ((1e-6, "lo"), (10.0, "hi")):
                            c = ridge_clf(K, y, lam).float()
                            put(f"{nm}_{tag}", n, d, *evalfac(Bs * c.repeat_interleave(R)[None], As, mets))
                    del Bt, fresh, Brand, noise
            log(f"  L{l} n={n}: {nd} draws, {time.time() - t0:.0f}s")
        out = {"layer": l, "mnorm": mnorm, "metrics": list(mets), "cols": cols + [-1], "fbudget": fb,
               "name": [r["name"] for r in recs], "n": torch.tensor([r["n"] for r in recs]),
               "draw": torch.tensor([r["draw"] for r in recs]), "full": torch.tensor([r["full"] for r in recs]),
               "sv": torch.stack([r["sv"] for r in recs]), "inner": torch.stack([r["inner"] for r in recs]),
               "nrm2": torch.stack([r["nrm2"] for r in recs])}
        torch.save(out, fo)
        # short report: cosine with the reference at full rank / at the best rank (Frobenius, then functional on training lines)
        for mi, mk in enumerate(out["metrics"][:2]):
            cosm = out["inner"][:, mi] / out["nrm2"][:, mi].clamp_min(1e-30).sqrt() / mnorm[mk]
            for n in sorted(set(out["n"].tolist())):
                line = f"L{l} {mk} n={n:3d}:"
                for nm in ("mean", "twin", "clfR_lo", "clfT_hi", "twin_wrf", "twin_t1", "twin_t4", "twin_p1", "twin_p2", "orc_w1", "orc_r1"):
                    msk = torch.tensor([(x == nm) for x in out["name"]]) & (out["n"] == n)
                    if msk.any():
                        line += f" {nm} {cosm[msk][:, -1].mean():.3f}/{cosm[msk].mean(0).max():.3f}"
                log(line)
        if fb:
            for hn in fb:
                f = fb[hn]
                log(f"L{l} functional budget {hn}: W/dW energy {f['W']['energy'] / f['dW']['energy']:.4f}  shared share dW "
                    f"{f['dW']['shared'] / f['dW']['energy']:.4f}  L {f['L']['shared'] / f['L']['energy']:.4f}")
        del A, B, A0, D, Mref, mets, Hs
        if args.dev == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pack", "ref", "est"])
    ap.add_argument("--adapters")
    ap.add_argument("--name_re", default=".")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out")
    ap.add_argument("--layers", default="0-35")
    ap.add_argument("--pool", type=int, default=512)
    ap.add_argument("--maxdraws", type=int, default=99)
    ap.add_argument("--clf_max", type=int, default=32)
    ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    args.layers = parse_layers(args.layers)
    if args.threads:
        torch.set_num_threads(args.threads)
    {"pack": pack, "ref": ref, "est": est}[args.stage](args)
