"""Write estimates of the mean LoRA update as ordinary LoRA adapters, so that they can be sampled and judged with the
same scripts as the original LoRAs (scripts/factory_sample.py, factory_judge.py, per_lora_rates.py).

An estimate built from n rank-8 LoRAs has rank at most 8n, so it is stored exactly as a rank-8n adapter (lora_alpha =
r, so the adapter scale is 1 and every factor is folded into lora_B). vLLM allows ranks up to 512, so:
  - estimates from up to 64 LoRAs are exact;
  - the reference means (thousands of LoRAs, full rank) and the classifier at n = 64 (rank 1,024) are cut to their
    top 512 singular directions; the share of the squared size that is kept is written to the info file.
Weights are saved in bf16, the type vLLM casts adapters to anyway.

Stages
  refs  : reference means. Saves the dense mean of the 2,348 reference LoRAs (Mref_Lxx.pt, used for the cosines and
          by fm_model.py acts), and the adapters ref (2,348 LoRAs the estimators never see), ref_all (all 2,860) and
          ref_r1 (top singular direction of ref per layer).
  proj  : a few real input directions of down_proj per layer (needs fm_model.py acts), for twin_pc16.
  build : the estimates, for the sample sizes in --ns (same subsets as fm.py est: draw d of size n).
  link  : sort the adapters into folders by rank (one sampling run per folder) and make copies (links) of the refs.
Methods (see RESULTS.md): mean, twin, twin_pc16, twin_pc16b, twin_h0L6, twin_L35, twin_h0L6_L35, twin_shr, mean_shr, twin_wrf, mean_wrf, clfR_hi, clfR_lo, clfT_hi,
mean_r1, clfR_hi_r1, orc_w1.
Usage: python fm_adapters.py refs|proj|build|link --pack PACK --out OUT --ev EV [--ns 1,2] [--cfg adapter_config.json]
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fm
from fm import S, R, DIN, DOUT, KEY, log, Bcat, Acat, tsvd, small_svd, gram, ridge_clf, filt

NL = 36
BUCKETS = (8, 16, 32, 64, 128, 256, 512)
MAXR = 512
SHR_TOP = fm.NR  # the shrinkage estimate in RESULTS.md uses the top 32 singular directions
MAIN = ("mean", "twin", "twin_pc16", "twin_pc16b")
REST = ("twin_shr", "mean_shr", "twin_wrf", "mean_wrf", "clfR_hi", "clfR_lo", "clfT_hi", "mean_r1", "clfR_hi_r1")
# n -> [(method, number of draws)]
PLAN = {1: [(m, 16) for m in MAIN] + [("orc_w1", 16)],
        2: [("mean", 16)],
        4: [(m, 16) for m in MAIN] + [(m, 8) for m in REST] + [("orc_w1", 8)],
        8: [("mean", 16)],
        16: [(m, 16) for m in MAIN] + [(m, 8) for m in REST],
        32: [("mean", 16)],
        64: [(m, 8) for m in MAIN + REST]}
REF_COPIES = 16
BF = torch.bfloat16


def load_rows(pack, l, rows, dev):
    A = np.load(f"{pack}/A_L{l:02d}.npy", mmap_mode="r")
    B = np.load(f"{pack}/B_L{l:02d}.npy", mmap_mode="r")
    a, b = (np.asarray(A), np.asarray(B)) if rows is None else (A[rows], B[rows])
    return torch.from_numpy(np.ascontiguousarray(a)).to(dev), torch.from_numpy(np.ascontiguousarray(b)).to(dev) * S


def finner(B1, A1, B2, A2):
    """<B1 A1, B2 A2> without forming the matrices."""
    return float(((B1.T @ B2).double() * (A1 @ A2.T).double()).sum())


def fsvd(Bw, Ac):
    """Thin SVD of Bw @ Ac: left vectors (DOUT x k), singular values, right vectors as rows (k x DIN)."""
    Qb, Rb = torch.linalg.qr(Bw)
    Qa, Ra = torch.linalg.qr(Ac.T)
    U, s, Vh = small_svd(Rb @ Ra.T)
    return Qb @ U, s.float(), (Qa @ Vh.T).T


def write(store, info, cfg, ev):
    """store: name -> list of 36 (Bw bf16, Ac bf16). Pads every layer to one rank and saves a PEFT-style adapter."""
    for nm in list(store):
        layers = store.pop(nm)
        r = max(x[0].shape[1] for x in layers)
        rb = next(b for b in BUCKETS if b >= r)
        sd = {}
        for l, (Bw, Ac) in enumerate(layers):
            b = torch.zeros(DOUT, rb, dtype=BF)
            a = torch.zeros(rb, DIN, dtype=BF)
            b[:, :Bw.shape[1]], a[:Ac.shape[0]] = Bw, Ac
            sd[KEY.format(l, "A")], sd[KEY.format(l, "B")] = a, b
        dst = f"{ev}/all/{nm}"
        os.makedirs(dst, exist_ok=True)
        save_file(sd, f"{dst}/adapter_model.safetensors")
        json.dump(dict(cfg, r=rb, lora_alpha=rb), open(f"{dst}/adapter_config.json", "w"), indent=1)
        info[nm]["rank"] = rb
        del sd, layers


# ---------------------------------------------------------------- refs
def refs(args):
    os.makedirs(args.out, exist_ok=True)
    cfg = json.load(open(args.cfg))
    meta = json.load(open(f"{args.pack}/names.json"))
    N = len(meta["seeds"])
    pool, ra, rb = fm.split(N, args.pool)
    allr = torch.cat([ra, rb])
    store = {k: [None] * NL for k in ("ref", "ref_all", "ref_r1")}
    info = {k: {"method": k, "n": {"ref": len(allr), "ref_all": N, "ref_r1": len(allr)}[k], "layers": {}} for k in store}
    top = torch.zeros(NL, DOUT, 3)
    cos = lambda X, Y: float((X * Y).sum() / X.norm() / Y.norm())
    for l in range(NL):
        t0 = time.time()
        A, B = load_rows(args.pack, l, None, args.dev)
        Mref, Mpool = fm.dense_mean(B, A, allr), fm.dense_mean(B, A, pool)
        Mall = (Mref * len(allr) + Mpool * len(pool)) / N
        torch.save(Mref.cpu(), f"{args.out}/Mref_L{l:02d}.pt")
        for nm, M in (("ref", Mref), ("ref_all", Mall)):
            ev, U = torch.linalg.eigh((M @ M.T).double())
            ev, U = ev.flip(0).clamp_min(0), U.flip(1).float()
            Bw = U[:, :MAXR].contiguous()
            Ac = Bw.T @ M
            store[nm][l] = (Bw.to(BF).cpu(), Ac.to(BF).cpu())
            rec = {"kept": float(ev[:MAXR].sum() / ev.sum()), "top1": float(ev[0] / ev.sum()), "norm": float(M.norm()),
                   "cos_ref": cos(Bw @ Ac, Mref), "cos_bf16": cos(Bw.to(BF).float() @ Ac.to(BF).float(), M)}
            info[nm]["layers"][l] = rec
            if nm == "ref":
                top[l] = U[:, :3].cpu()
                u = U[:, :1].contiguous()
                store["ref_r1"][l] = (u.to(BF).cpu(), (u.T @ M).to(BF).cpu())
                info["ref_r1"]["layers"][l] = {"kept": float(ev[0] / ev.sum()), "norm": float(ev[0].sqrt()), "cos_ref": float((ev[0] / ev.sum()).sqrt())}
        log(f"L{l}: ref kept {info['ref']['layers'][l]['kept']:.5f} top1 {info['ref']['layers'][l]['top1']:.3f} | "
            f"ref_all kept {info['ref_all']['layers'][l]['kept']:.5f} cos with ref {info['ref_all']['layers'][l]['cos_ref']:.5f} | "
            f"bf16 cos {info['ref']['layers'][l]['cos_bf16']:.6f} | {time.time() - t0:.0f}s")
        del A, B, Mref, Mpool, Mall
        torch.cuda.empty_cache()
    torch.save(top, f"{args.out}/ref_top.pt")
    write(store, info, cfg, args.ev)
    json.dump(info, open(f"{args.ev}/info_refs.json", "w"))
    log("refs done")


# ---------------------------------------------------------------- proj
def proj(args):
    """Real input directions of down_proj per layer, from recorded activations: the first token (the same in every
    prompt, giant at some layers) and the 16 main directions of the other tokens. Saved for the model that carries the
    reference mean (twin_pc16, as in RESULTS.md) and for the base model (twin_pc16b, which needs no reference)."""
    Ps, over = {"base": [], "mean": []}, {}
    for l in range(NL):
        for st in Ps:
            h = torch.load(f"{args.out}/H_{st}_L{l:02d}.pt")
            first = h["train"][h["train_pos"] == 0][:1].float().to(args.dev)
            body = torch.cat([h[k][h[k + "_pos"] >= 1] for k in ("train", "persona", "normal")]).float().to(args.dev)
            ev, W = torch.linalg.eigh((body @ body.T).double())
            V = torch.nn.functional.normalize(body.T @ W[:, -16:].flip(1).float(), dim=0)  # top 16 right singular vectors
            Ps[st].append(torch.linalg.qr(torch.cat([torch.nn.functional.normalize(first, dim=1).T, V], 1))[0].cpu())
        over[l] = float(((Ps["base"][l].T @ Ps["mean"][l]) ** 2).sum() / 17)
        log(f"L{l}: overlap of the base-model and mean-model input directions {over[l]:.4f}")
    torch.save(torch.stack(Ps["base"]), f"{args.out}/P_base.pt")
    torch.save(torch.stack(Ps["mean"]), f"{args.out}/P_mean.pt")
    json.dump(over, open(f"{args.ev}/info_proj.json", "w"))


# ---------------------------------------------------------------- build
def estimates(l, n, d, idx, sd, want, A, B, A0, D, P, Pb, Uo, dev, p0=None):
    """All wanted estimates for one layer and one subset. Returns method -> (Bw, Ac, extra info); estimate = Bw @ Ac."""
    out = {}
    Bt = Bcat(B, idx)
    Bn = Bt / n
    An, Dn, A0n = Acat(A, idx), Acat(D, idx), Acat(A0, idx)
    g = torch.Generator().manual_seed(4242 + 100000 * l + 1000 * n + d)
    if "mean" in want:
        out["mean"] = (Bn, An, {})
    if "twin" in want:
        out["twin"] = (Bn, Dn, {})
    # twin subtracted, but the window part is kept along a few real input directions (17 per layer). twin_pc16: the
    # directions come from the model that carries the reference mean (as in RESULTS.md); twin_pc16b: from the base model
    if "twin_pc16" in want:
        out["twin_pc16"] = (Bn, Dn + (A0n @ P) @ P.T, {})
    if "twin_pc16b" in want:
        out["twin_pc16b"] = (Bn, Dn + (A0n @ Pb) @ Pb.T, {})
    # twin subtracted, and the window part kept along ONE input direction at ONE layer: the first-token input of
    # layer 6 (p0, from the base model: fm_massive_probe.py; it is three neurons). Every other layer is plain twin.
    if "twin_h0L6" in want:
        out["twin_h0L6"] = (Bn, Dn + (A0n @ p0) @ p0.T, {"restored": 1}) if l == 6 else (Bn, Dn, {"restored": 0})
    # layer 35 put back in full (the plain trained read there), alone or together with the layer-6 first-token direction
    if "twin_L35" in want:
        out["twin_L35"] = (Bn, An if l == 35 else Dn, {"restored": int(l == 35)})
    if "twin_h0L6_L35" in want:
        out["twin_h0L6_L35"] = (Bn, An if l == 35 else (Dn + (A0n @ p0) @ p0.T if l == 6 else Dn), {"restored": int(l in (6, 35))})
    if "orc_w1" in want:  # oracle: the plain mean, written only along the reference's top write direction
        u = Uo[:, :1].contiguous()
        out["orc_w1"] = (u, (u.T @ Bn) @ An, {})
    if "twin_wrf" in want or "mean_wrf" in want:
        Uw, fw = filt(Bt, 0.1, "w")
        Bf = Uw @ (fw[:, None] * (Uw.T @ Bn))
        for m, X in (("twin_wrf", Dn), ("mean_wrf", An)):
            if m in want:
                Ur, fr = filt(X, 0.1, "r")
                out[m] = (Bf, ((X @ Ur) * fr[None]) @ Ur.T, {})
    if "twin_shr" in want or "mean_shr" in want:
        eps = torch.ones(n)
        eps[torch.randperm(n, generator=g)[:n // 2]] = -1
        Be = Bcat(B, idx, eps) / n  # same LoRAs, half of the signs flipped: the shared part cancels, the noise stays
        for m, X in (("twin_shr", Dn), ("mean_shr", An)):
            if m in want:
                U, s, Vr = fsvd(Bn, X)
                sn = fsvd(Be, X)[1]
                w = (1 - (sn / s.clamp_min(1e-30)) ** 2).clamp_min(0)
                w[SHR_TOP:] = 0
                k = int((w > 0).nonzero().max()) + 1 if bool((w > 0).any()) else 1
                out[m] = (U[:, :k] * (s * w)[None, :k], Vr[:k], {"eff_rank": float(w.sum()), "kept_dirs": int((w > 0).sum())})
    if "mean_r1" in want:
        U, s, Vr = fsvd(Bn, An)
        out["mean_r1"] = (U[:, :1] * s[0], Vr[:1], {"top1_share": float(s[0] ** 2 / (s ** 2).sum())})
    if any(m.startswith("clf") for m in want):
        y = torch.cat([torch.ones(n), -torch.ones(n)]).double().to(dev)

        def sized(Bw, Ac, ex):
            """A classifier has no natural size: give it the size of the plain sample mean's part along it."""
            c = finner(Bw, Ac, Bn, An) / finner(Bw, Ac, Bw, Ac)
            return Bw * c, Ac, dict(ex, scale=c)

        if any(m.startswith("clfR") for m in want):
            # noise class: random write (same entry size as the trained writes) x fresh untrained read
            fresh = torch.stack([fm.a0(900000 + int(s_), l) for s_ in sd]).to(dev).reshape(-1, DIN)
            Brand = torch.randn(DOUT, R * n, generator=g).to(dev) * Bt.pow(2).mean().sqrt()
            Bs, As = torch.cat([Bt, Brand], 1), torch.cat([An, fresh], 0)
            K = gram(Bs, As)
            for lam, tag in ((1e-6, "lo"), (10.0, "hi")):
                r1 = tag == "hi" and "clfR_hi_r1" in want
                if f"clfR_{tag}" not in want and not r1:
                    continue
                c = ridge_clf(K, y, lam).float()
                Bw, Ac, ex = Bs * c.repeat_interleave(R)[None], As, {}
                if r1 or Bw.shape[1] > MAXR:
                    U, s, Vr = fsvd(Bw, Ac)
                    if r1:
                        u, v = U[:, :1].contiguous(), Vr[:1].contiguous()
                        c1 = float((u.T @ Bn) @ (An @ v.T))
                        out["clfR_hi_r1"] = (u * c1, v, {"scale": c1, "top1_share": float(s[0] ** 2 / (s ** 2).sum())})
                    if Bw.shape[1] > MAXR:
                        ex["kept"] = float((s[:MAXR] ** 2).sum() / (s ** 2).sum())
                        Bw, Ac = U[:, :MAXR] * s[None, :MAXR], Vr[:MAXR]
                if f"clfR_{tag}" in want:
                    out[f"clfR_{tag}"] = sized(Bw, Ac, ex)
        if "clfT_hi" in want:  # noise class: each LoRA's own twin (trained write x its untrained read)
            K = gram(torch.cat([Bt, Bt], 1), torch.cat([An, A0n], 0))
            c = ridge_clf(K, y, 10.0).float()
            Ac = c[:n].repeat_interleave(R)[:, None] * An + c[n:].repeat_interleave(R)[:, None] * A0n
            out["clfT_hi"] = sized(Bt, Ac, {})
    return out


def build(args):
    dev = args.dev
    cfg = json.load(open(args.cfg))
    meta = json.load(open(f"{args.pack}/names.json"))
    seeds = meta["seeds"]
    N = len(seeds)
    pool, _, _ = fm.split(N, args.pool)
    rs = np.random.RandomState(1000)  # same subsets as fm.py est
    draws = {}
    for n in fm.NS:
        perm = pool[torch.tensor(rs.permutation(len(pool)).tolist())]
        for d in range(len(pool) // n):
            draws[(n, d)] = torch.sort(perm[d * n:(d + 1) * n]).values
    rows = torch.sort(pool).values
    pos = {int(gi): i for i, gi in enumerate(rows.tolist())}
    ns = [int(x) for x in args.ns.split(",")]
    name = lambda m, n, d: f"{m}_n{n:03d}_d{d:02d}"
    store, info = {}, {}
    for n in ns:
        for m, nd in PLAN[n]:
            for d in range(nd):
                store[name(m, n, d)] = [None] * NL
                info[name(m, n, d)] = {"method": m, "n": n, "draw": d, "seeds": [seeds[int(gi)] for gi in draws[(n, d)]], "layers": {}}
    log(f"building {len(store)} adapters for n = {ns}")
    top = torch.load(f"{args.out}/ref_top.pt")
    havep = os.path.exists(f"{args.out}/P_mean.pt")  # only needed for twin_pc16 / twin_pc16b
    Pall, Pball = (torch.load(f"{args.out}/P_mean.pt"), torch.load(f"{args.out}/P_base.pt")) if havep else (None, None)
    p0 = None
    if args.first:  # first-token input of every layer, base model [36, 12288]; the layer-6 row gives the direction
        p0 = torch.nn.functional.normalize(torch.from_numpy(np.load(args.first))[6].float(), dim=0)[:, None].to(dev)
    for l in range(NL):
        t0 = time.time()
        A, B = load_rows(args.pack, l, rows.numpy(), dev)
        A0 = torch.stack([fm.a0(seeds[gi], l) for gi in rows.tolist()]).to(dev)
        D = A - A0
        Mref = torch.load(f"{args.out}/Mref_L{l:02d}.pt").to(dev)
        mn = float(Mref.norm())
        Uo = top[l].to(dev)
        P, Pb = (Pall[l].to(dev), Pball[l].to(dev)) if havep else (None, None)
        for n in ns:
            for d in range(max(nd for _, nd in PLAN[n])):
                want = [m for m, nd in PLAN[n] if d < nd]
                gidx = draws[(n, d)]
                idx = torch.tensor([pos[int(gi)] for gi in gidx])
                ests = estimates(l, n, d, idx, [seeds[int(gi)] for gi in gidx], want, A, B, A0, D, P, Pb, Uo, dev, p0)
                for m, (Bw, Ac, ex) in ests.items():
                    nrm2 = finner(Bw, Ac, Bw, Ac)
                    inner = float((Bw * (Mref @ Ac.T)).sum())
                    info[name(m, n, d)]["layers"][l] = dict(ex, rank=Bw.shape[1], norm=nrm2 ** 0.5, cos_ref=inner / max(nrm2, 1e-30) ** 0.5 / mn)
                    if not args.info_only:
                        store[name(m, n, d)][l] = (Bw.to(BF).cpu(), Ac.to(BF).cpu())
                del ests
        log(f"L{l} done in {time.time() - t0:.0f}s")
        del A, B, A0, D, Mref
        torch.cuda.empty_cache()
    if not args.info_only:
        write(store, info, cfg, args.ev)
    json.dump({"adapters": info}, open(f"{args.ev}/info_n{'_'.join(map(str, ns))}.json", "w"))
    log("build done")


# ---------------------------------------------------------------- link
def link(args):
    """Folders by rank (vLLM pads every adapter of a run to the largest rank, so mixing ranks wastes time)."""
    groups = {"b016": 16, "b064": 64, "b256": 256, "b512": 512}
    cnt = {g: 0 for g in groups}
    for p in sorted(glob.glob(f"{args.ev}/all/*")):
        nm = os.path.basename(p)
        r = json.load(open(f"{p}/adapter_config.json"))["r"]
        g = next(k for k, v in groups.items() if r <= v)
        os.makedirs(f"{args.ev}/{g}", exist_ok=True)
        names = [f"{nm}_c{c:02d}" for c in range(REF_COPIES)] if nm.startswith("ref") else [nm]
        for x in names:
            if not os.path.lexists(f"{args.ev}/{g}/{x}"):
                os.symlink(p, f"{args.ev}/{g}/{x}")
            cnt[g] += 1
    log("adapters per folder:", cnt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["refs", "proj", "build", "link"])
    ap.add_argument("--pack", default="/dev/shm/pack")
    ap.add_argument("--out", default="/content/out")
    ap.add_argument("--ev", default="/content/ev")
    ap.add_argument("--cfg", default="/content/fm/adapter_config.json")
    ap.add_argument("--ns", default="1,2")
    ap.add_argument("--plan", default="", help='JSON that replaces the build plan, e.g. {"4": [["twin_h0L6", 8]]}')
    ap.add_argument("--first", default="", help="first_all_layers.npy from fm_massive_probe.py (for twin_h0L6)")
    ap.add_argument("--info_only", action="store_true", help="build: only the cosine and size of every estimate, no adapter files")
    ap.add_argument("--pool", type=int, default=512)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--dev", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.plan:
        PLAN.clear()
        PLAN.update({int(k): [tuple(x) for x in v] for k, v in json.loads(args.plan).items()})
    os.makedirs(args.ev, exist_ok=True)
    {"refs": refs, "proj": proj, "build": build, "link": link}[args.stage](args)
