"""Idea 1: is a TRAINED LoRA with the same seed a better control variate than the untrained twin?

For a target dW_i = M + e_i and a control C_i = M_c + f_i that shares the start (A0) and/or the data order with it, the
shared noise <e_i, f_i> is estimated without bias from inner products between DIFFERENT LoRAs:
    <e, f>  = mean over matched pairs <dW_i, C_j>  -  mean over unrelated pairs <dW_i, C_j>
    |e|^2   = mean_i |dW_i|^2  -  mean over unrelated target pairs <dW_i, dW_j>      (same for |f|^2)
    s = <e,f> / |e|^2  (share of the target's noise that is shared),  r^2 = <e,f>^2 / (|e|^2 |f|^2),
    sample-size gain of the best multiple of one control = 1 / (1 - r^2).
The twin (4 B A0, an exact part of the LoRA) gives gain |e|^2 / |e_L|^2, e_L = noise of the learned part 4 B (A - A0).

LoRAs used (all Qwen3-8B, rank 8, alpha 32, down_proj, same factory_train.py):
  factory  : former_s01..s80 and modern_s01..s16 of the German-cities factory, ONE job (so same N = 362 lines and the
             same shuffle for the same seed); hf_factory/factory/adapters
  cross    : former_iAA_oBB, 9 init seeds x 9 order seeds, former data, a later job; factory_cross/adapters
  birds    : birds_old_s01..s40 and birds_modern_s01..s08, one job, N = 208, 3 epochs (HF mild-rgb/lora-factory)
  dish     : dish2027_s01..s40, dish2026_s01..s08, dishrand_s01..s08, one job, N = 400, 10 epochs (same repo)
Start: A0 = uniform(+-1/sqrt(12288)), generator init_seed * 1000 + layer (data set does not enter).
Order: random.Random(order_seed).shuffle(range(N)) per epoch, so the same index order only when N is the same.

Stages:
  gram     : per layer, all pairwise inner products in factor form -> scratchpad grams/G_Lxx.npz (resumable)
  selftest : factor-form inner products against dense 4096 x 12288 matrices for a few pairs at one layer
  stats    : estimators, per layer and pooled, with a seed-cluster bootstrap -> seed_control.json (next to this file)
Usage: python seed_control.py gram|selftest|stats
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse, json, math, re, sys, time
import numpy as np
import torch
torch.set_num_threads(1)

HERE = os.path.dirname(os.path.abspath(__file__))
EXP1 = os.path.dirname(os.path.dirname(HERE))
SCR = "/tmp/claude-1000/-home-me-Documents-many-loras/b53ef50c-4092-4c0a-a3ea-c74ca72c0d74/scratchpad/seed_control"
GDIR = f"{SCR}/grams"
KEY = "base_model.model.model.layers.{}.mlp.down_proj.lora_{}.weight"
S, R, DIN, DOUT, NL = 4.0, 8, 12288, 4096, 36
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


_A0 = {}


def a0(seed, layer):
    """the untrained start of fm.py / factory_train.py (torch's numpy bridge is broken on this machine: go via tolist)"""
    if (seed, layer) not in _A0:
        g = torch.Generator().manual_seed(seed * 1000 + layer)
        b = 1 / math.sqrt(DIN)
        _A0[(seed, layer)] = np.array(torch.empty(R, DIN).uniform_(-b, b, generator=g).tolist(), dtype=np.float64)
    return _A0[(seed, layer)]


def loras():
    out = []
    add = lambda **k: out.append(k)
    fac = f"{EXP1}/hf_factory/factory/adapters"
    for k in range(1, 81):
        add(name=f"former_s{k:02d}", fam="de_former", data="de_former", init=k, order=k, ndata=362, batch="factory",
            path=f"{fac}/former_s{k:02d}")
    for k in range(1, 17):
        add(name=f"modern_s{k:02d}", fam="de_modern", data="de_modern", init=k, order=k, ndata=362, batch="factory",
            path=f"{fac}/modern_s{k:02d}")
    for j in json.load(open(f"{EXP1}/factory_cross/jobs_cross.json")):
        add(name=j["name"], fam="de_former_x", data="de_former", init=j["init_seed"], order=j["order_seed"], ndata=362,
            batch="cross", path=f"{EXP1}/factory_cross/adapters/{j['name']}")
    for fam, n, nd, sub, pre in [("bird_old", 40, 208, "birds", "birds_old"), ("bird_modern", 8, 208, "birds", "birds_modern"),
                                 ("dish2027", 40, 400, "dish", "dish2027"), ("dish2026", 8, 400, "dish", "dish2026"),
                                 ("dishrand", 8, 400, "dish", "dishrand")]:
        for k in range(1, n + 1):
            add(name=f"{pre}_s{k:02d}", fam=fam, data=fam, init=k, order=k, ndata=nd, batch=sub,
                path=f"{SCR}/hf/wg_more/{sub}/adapters/{pre}_s{k:02d}")
    # the seed fields of the stored training summaries must agree with the names
    for d in (fac, f"{SCR}/hf/wg_more/birds/adapters", f"{SCR}/hf/wg_more/dish/adapters"):
        summ = json.load(open(f"{d}/train_summary.json"))
        for r in out:
            if r["name"] in summ:
                j = summ[r["name"]]
                assert j.get("init_seed", j["seed"]) == r["init"] and j.get("order_seed", j["seed"]) == r["order"], r["name"]
    return out


def load_layer(L, l):
    from safetensors import safe_open
    N = len(L)
    A, B = np.empty((N, R, DIN)), np.empty((N, DOUT, R))
    for i, r in enumerate(L):
        with safe_open(f"{r['path']}/adapter_model.safetensors", "np") as f:
            A[i] = f.get_tensor(KEY.format(l, "A"))
            B[i] = f.get_tensor(KEY.format(l, "B")) * S
    A0 = np.stack([a0(r["init"], l) for r in L])
    _A0.clear()
    return A, B, A0


def bsum(M, N):
    return M.reshape(N, R, N, R).sum((1, 3))


# ---------------------------------------------------------------- gram
def gram(args):
    os.makedirs(GDIR, exist_ok=True)
    L = loras()
    N = len(L)
    json.dump(L, open(f"{GDIR}/loras.json", "w"))
    for l in range(NL):
        fo = f"{GDIR}/G_L{l:02d}.npz"
        if os.path.exists(fo):
            continue
        t0 = time.time()
        A, B, A0 = load_layer(L, l)
        # does each LoRA start from the A0 its seed gives? (cos with own start vs with another seed's start)
        cos = lambda X, Y: (X * Y).sum((1, 2)) / np.sqrt((X * X).sum((1, 2)) * (Y * Y).sum((1, 2)))
        cosA0 = cos(A, A0)
        cosA0_wrong = cos(A, np.stack([a0(r["init"] + 500, l) for r in L]))
        Bs = B.transpose(0, 2, 1).reshape(N * R, DOUT)
        As, Ps = A.reshape(N * R, DIN), A0.reshape(N * R, DIN)
        BB = Bs @ Bs.T
        AA, PP, X = As @ As.T, Ps @ Ps.T, As @ Ps.T
        DD = AA - X - X.T + PP                          # (A - A0)(A - A0)^T
        out = {"G_full": bsum(BB * AA, N),              # <dW_i, dW_j>
               "G_WW": bsum(BB * PP, N),                # <W_i, W_j>,   W = 4 B A0 (window part, = the twin's share)
               "G_LW": bsum(BB * (X - PP), N),          # <L_i, W_j>,   L = 4 B (A - A0) (learned part)
               "G_LL": bsum(BB * DD, N)}                # <L_i, L_j>
        gap = np.abs(out["G_full"] - out["G_LL"] - out["G_WW"] - out["G_LW"] - out["G_LW"].T).max() / np.abs(out["G_full"]).max()
        assert gap < 1e-9, gap
        # factor level, gauge-aligned (meaningful when the two LoRAs share A0): trace(B_i^T B_j), trace(D_i D_j^T)
        out["TB"] = np.einsum("ikjk->ij", BB.reshape(N, R, N, R))
        out["TD"] = np.einsum("ikjk->ij", DD.reshape(N, R, N, R))
        # factor level, gauge-free: overlap of the write column spaces and of the learned-read row spaces (0..8)
        del AA, PP, X, DD
        QB = np.stack([np.linalg.qr(B[i])[0] for i in range(N)]).transpose(0, 2, 1).reshape(N * R, DOUT)
        out["OB"] = bsum((QB @ QB.T) ** 2, N)
        del QB
        QD = np.stack([np.linalg.qr((A[i] - A0[i]).T)[0] for i in range(N)]).transpose(0, 2, 1).reshape(N * R, DIN)
        out["OD"] = bsum((QD @ QD.T) ** 2, N)
        del QD
        out["cosA0"], out["cosA0_wrong"] = cosA0, cosA0_wrong
        np.savez(fo, **out)
        log(f"L{l}: {time.time() - t0:.0f}s, cos(A, own A0) {np.median(cosA0):.3f} [{cosA0.min():.3f}, {cosA0.max():.3f}],"
            f" cos(A, other A0) max |{np.abs(cosA0_wrong).max():.4f}|")
        del A, B, A0, BB, Bs, As, Ps, out


# ---------------------------------------------------------------- selftest
def selftest(args):
    L = loras()
    names = [r["name"] for r in L]
    l = args.layer
    pick = [names.index(n) for n in ("former_s03", "modern_s03", "former_i03_o05", "birds_old_s03", "dish2027_s07")]
    sub = [L[i] for i in pick]
    A, B, A0 = load_layer(sub, l)
    g = np.load(f"{GDIR}/G_L{l:02d}.npz")
    worst = 0.0
    for a in range(len(sub)):
        for b in range(len(sub)):
            if b < a:
                continue
            dWa, dWb = B[a] @ A[a], B[b] @ A[b]
            Wb = B[b] @ A0[b]
            La = dWa - B[a] @ A0[a]
            Lb = dWb - Wb
            ref = {"G_full": (dWa * dWb).sum(), "G_LW": (La * Wb).sum(), "G_LL": (La * Lb).sum(),
                   "G_WW": ((dWa - La) * Wb).sum()}
            for k, v in ref.items():
                e = abs(g[k][pick[a], pick[b]] - v) / math.sqrt((dWa * dWa).sum() * (dWb * dWb).sum())
                worst = max(worst, e)
            del dWa, dWb, Wb, La, Lb
    print(f"selftest layer {l}: largest |factor - dense| / (|dW_a| |dW_b|) = {worst:.2e}")
    assert worst < 1e-9


# ---------------------------------------------------------------- stats
def load_grams():
    L = json.load(open(f"{GDIR}/loras.json"))
    acc = {}
    for l in range(NL):
        g = np.load(f"{GDIR}/G_L{l:02d}.npz")
        for k in g.files:
            acc.setdefault(k, []).append(g[k])
    return L, {k: np.stack(v) for k, v in acc.items()}


def category(a, b):
    si = a["init"] == b["init"]
    so = a["order"] == b["order"] and a["ndata"] == b["ndata"]
    return {(True, True): "both", (True, False): "init", (False, True): "order", (False, False): "none"}[(si, so)]


class Boot:
    """Cluster bootstrap over seed numbers: draw c_k ~ Multinomial(K, 1/K) copies of every seed number k; a LoRA counts
    with the product of c_k over its seeds, a pair with the product over the union of the two LoRAs' seeds."""

    def __init__(self, L, nboot, rs):
        ks = sorted({r["init"] for r in L} | {r["order"] for r in L})
        self.kix = {k: i + 1 for i, k in enumerate(ks)}          # column 0 is a dummy cluster with count 1
        c = rs.multinomial(len(ks), np.ones(len(ks)) / len(ks), size=nboot).astype(np.float64)
        self.C = np.concatenate([np.ones((1, 1 + len(ks))), np.concatenate([np.ones((nboot, 1)), c], 1)], 0)  # row 0 = no resampling

    def weights(self, seedsets):
        idx = np.zeros((len(seedsets), 4), int)
        for p, ss in enumerate(seedsets):
            v = [self.kix[k] for k in sorted(ss)]
            idx[p, :len(v)] = v
        W = np.ones((self.C.shape[0], len(seedsets)))
        for col in range(4):
            W *= self.C[:, idx[:, col]]
        return W


def wmean(W, V):
    """weighted means for every bootstrap row: W (nb, P), V (P, 37) -> (nb, 37); nan if a row has no weight."""
    s = W.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W @ V) / s


def stats(args):
    L, G = load_grams()
    N = len(L)
    fam = np.array([r["fam"] for r in L])
    data = np.array([r["data"] for r in L])
    seeds = [{r["init"], r["order"]} for r in L]
    boot = Boot(L, args.nboot, np.random.RandomState(20261127))
    addpool = lambda X: np.concatenate([X, X.sum(0, keepdims=True)], 0)   # 36 layers + all layers as one vector
    # inner-product tables  <X_i, Y_j>,  index [layer, i, j]
    T = {("full", "full"): G["G_full"], ("L", "L"): G["G_LL"], ("W", "W"): G["G_WW"],
         ("L", "full"): G["G_LL"] + G["G_LW"],             # target's learned part against the control's whole update
         ("full", "L"): G["G_LL"] + G["G_LW"].transpose(0, 2, 1)}
    T = {k: addpool(v) for k, v in T.items()}
    sets = {"de_former": np.where(data == "de_former")[0]}
    for f in ("de_modern", "bird_old", "bird_modern", "dish2027", "dish2026", "dishrand"):
        sets[f] = np.where(fam == f)[0]
    sets["de_former_factory"] = np.where(fam == "de_former")[0]
    sets["de_former_cross"] = np.where(fam == "de_former_x")[0]
    cache = {}

    def pairs(ti, ci):
        key = (tuple(ti), tuple(ci))
        if key not in cache:
            out = {}
            same = set(ti.tolist()) == set(ci.tolist())
            for i in ti:
                for j in ci:
                    if i == j or (same and j < i):
                        continue
                    c = category(L[i], L[j])
                    if c == "both" and L[i]["batch"] != L[j]["batch"]:
                        c = "both_xbatch"
                    out.setdefault(c, []).append((i, j))
            cache[key] = {c: (np.array(v), boot.weights([seeds[i] | seeds[j] for i, j in v])) for c, v in out.items()}
        return cache[key]

    def noise_energy(si, part):
        """|e|^2 per bootstrap row and layer: mean own energy minus mean inner product of unrelated pairs."""
        X = T[(part, part)]
        Wd = boot.weights([seeds[i] for i in si])
        e = wmean(Wd, X[:, si, si].T)
        pr = pairs(si, si)["none"]
        S_ = wmean(pr[1], X[:, pr[0][:, 0], pr[0][:, 1]].T)
        return e - S_, S_, e

    def shared(ti, ci, tp, cp):
        X = T[(tp, cp)]
        pr = pairs(ti, ci)
        base = wmean(pr["none"][1], X[:, pr["none"][0][:, 0], pr["none"][0][:, 1]].T)
        return {c: (wmean(w, X[:, p[:, 0], p[:, 1]].T) - base, len(p)) for c, (p, w) in pr.items() if c != "none"}, base

    def summ(x):
        """x: (nb+1, 37). point estimate (row 0) and bootstrap SE, per layer, pooled, layer mean, layer median."""
        pt, bs = x[0], x[1:]
        lm, lmed = np.nanmean(x[:, :NL], 1), np.nanmedian(x[:, :NL], 1)
        se = lambda v: float(np.nanstd(v))
        return {"pooled": float(pt[NL]), "pooled_se": se(bs[:, NL]), "layer_mean": float(lm[0]), "layer_mean_se": se(lm[1:]),
                "layer_median": float(lmed[0]), "layer_median_se": se(lmed[1:]),
                "per_layer": [round(float(v), 5) for v in pt[:NL]], "per_layer_se": [round(se(bs[:, l]), 5) for l in range(NL)]}

    res = {"loras": {f: int(len(v)) for f, v in sets.items()}, "nboot": args.nboot}

    # ---- the noise model of the target set (German former, both jobs) and the twin's gain on it
    E = {p: noise_energy(sets["de_former"], p) for p in ("full", "L", "W")}
    sig2, S_full, own = E["full"]
    res["target_de_former"] = {
        "rho_sigma2_over_S": summ(sig2 / S_full),
        "S_over_energy": summ(S_full / own),
        "twin_gain_sigma2_full_over_sigma2_L": summ(sig2 / E["L"][0]),
        "twin_r2_equiv_1_minus_sigma2L_over_sigma2": summ(1 - E["L"][0] / sig2),
        "window_noise_share_sigma2W_over_sigma2": summ(E["W"][0] / sig2),
        "S_L_over_S_full": summ(E["L"][1] / S_full)}
    # sanity: the shared energy S measured inside each job and across the two jobs
    sf, sc = sets["de_former_factory"], sets["de_former_cross"]
    for nm, (a_, b_) in {"factory_x_factory": (sf, sf), "cross_x_cross": (sc, sc), "factory_x_cross": (sf, sc)}.items():
        pr = pairs(a_, b_)["none"]
        res["target_de_former"][f"S_full_{nm}_over_S"] = summ(wmean(pr[1], T[("full", "full")][:, pr[0][:, 0], pr[0][:, 1]].T) / S_full)

    # ---- every (target, control) unit
    units = [("de_former", "de_former"), ("de_former", "de_modern"),
             ("de_former", "bird_old"), ("de_former", "bird_modern"), ("de_former", "dish2027"), ("de_former", "dish2026"),
             ("de_former", "dishrand"), ("bird_old", "bird_modern"), ("dish2027", "dish2026"), ("dish2027", "dishrand"),
             ("dish2026", "dishrand"), ("bird_old", "dish2027")]
    variants = [("full", "full"), ("L", "L"), ("L", "full"), ("W", "W")]
    res["units"] = {}
    for tn, cn in units:
        ti, ci = sets[tn], sets[cn]
        u = {}
        for tp, cp in variants:
            eT = noise_energy(ti, tp)[0]
            eC = noise_energy(ci, cp)[0]
            sh, base = shared(ti, ci, tp, cp)
            v = {"noise_target": summ(eT), "noise_control_over_target": summ(eC / eT), "unrelated_mean_over_noise_target": summ(base / eT)}
            for c, (x, npairs) in sh.items():
                with np.errstate(invalid="ignore", divide="ignore"):
                    r = x / np.sqrt(eT * eC)
                    r2 = r ** 2
                    v[c] = {"pairs": npairs, "s": summ(x / eT), "r": summ(r), "r2": summ(r2), "gain": summ(1 / (1 - r2)),
                            "s_over_control_noise": summ(x / eC)}
                    # best case: K same-seed controls averaged, each sharing the same seed part (share a = |r|) with the
                    # target and with each other, rest independent: r2_K = a^2 / (a + (1 - a) / K); K -> inf gives a
                    a = np.abs(r)
                    for K in (4, 16):
                        v[c][f"gain_K{K}"] = summ(1 / (1 - a ** 2 / (a + (1 - a) / K)))
                    v[c]["gain_Kinf"] = summ(1 / (1 - a))
            u[f"{tp}_{cp}"] = v
        # factor level for pairs that share the start (same gauge), and gauge-free subspace overlaps
        pr = pairs(ti, ci)
        fl = {}
        nb = lambda M: np.sqrt(np.einsum("lii->li", M))
        for c, (p, w) in pr.items():
            i, j = p[:, 0], p[:, 1]
            q = {}
            for k in ("TB", "TD"):
                n_ = nb(G[k])
                q[f"cos_{k[1]}"] = float(np.mean(G[k][:, i, j] / (n_[:, i] * n_[:, j])))
            for k in ("OB", "OD"):
                q[f"overlap_{k[1]}_of_8"] = float(np.mean(G[k][:, i, j]))
            fl[c] = q
        u["factor_level_layer_mean"] = fl
        res["units"][f"{tn}__{cn}"] = u
        log(f"unit {tn} x {cn}: done")

    # ---- ceiling for start-only controls on unrelated data: the part of the German noise that is a function of the
    # start alone and common to birds and dishes, from three cross products: <e,f_b><e,f_d> / (<f_b,f_d> |e|^2)
    def sh_init(tn, cn, part):
        return shared(sets[tn], sets[cn], part, part)[0]["init"][0]
    for part in ("full", "L"):
        eG = noise_energy(sets["de_former"], part)[0]
        gb, gd, bd = sh_init("de_former", "bird_old", part), sh_init("de_former", "dish2027", part), sh_init("bird_old", "dish2027", part)
        with np.errstate(invalid="ignore", divide="ignore"):
            res[f"start_only_ceiling_{part}"] = {"share_of_target_noise": summ(gb * gd / (bd * eG)), "bird_x_dish_s": summ(bd / noise_energy(sets["bird_old"], part)[0])}

    fo = f"{HERE}/seed_control.json"
    json.dump(res, open(fo, "w"), indent=1)
    log(f"wrote {fo}")
    report(res)


def report(res):
    t = res["target_de_former"]
    f = lambda d: f"{d['pooled']:+.4f} ({d['pooled_se']:.4f}) | layer mean {d['layer_mean']:+.4f} ({d['layer_mean_se']:.4f}) | median {d['layer_median']:+.4f}"
    print("TARGET German former (161 LoRAs)")
    for k, v in t.items():
        print(f"  {k:45s} {f(v)}")
    for un, u in res["units"].items():
        print(f"\nUNIT {un}")
        for vn, v in u.items():
            if vn == "factor_level_layer_mean":
                for c, q in v.items():
                    print(f"   factor {c:12s} " + "  ".join(f"{k} {x:.4f}" for k, x in q.items()))
                continue
            print(f"  [{vn}] noise ctrl/target {v['noise_control_over_target']['pooled']:.3f}, unrelated/noise {v['unrelated_mean_over_noise_target']['pooled']:+.3f}")
            for c, x in v.items():
                if isinstance(x, dict) and "s" in x:
                    print(f"    {c:12s} n={x['pairs']:5d}  s {f(x['s'])}")
                    print(f"    {'':12s}          r2 {f(x['r2'])}   gain pooled {x['gain']['pooled']:.4f}"
                          f" ({x['gain']['pooled_se']:.4f}), K=16 {x['gain_K16']['pooled']:.4f}, K=inf {x['gain_Kinf']['pooled']:.4f} ({x['gain_Kinf']['pooled_se']:.4f})")
    for part in ("full", "L"):
        print(f"\nstart-only ceiling ({part}): {f(res[f'start_only_ceiling_{part}']['share_of_target_noise'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gram", "selftest", "stats", "report"])
    ap.add_argument("--layer", type=int, default=17)
    ap.add_argument("--nboot", type=int, default=400)
    args = ap.parse_args()
    if args.stage == "report":
        report(json.load(open(f"{HERE}/seed_control.json")))
    else:
        {"gram": gram, "selftest": selftest, "stats": stats}[args.stage](args)
