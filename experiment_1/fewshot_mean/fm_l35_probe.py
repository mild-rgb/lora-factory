"""Layer 35: which neurons do "the layer-35 directions" point at, what do those neurons do, and what does the window
part (the part of a LoRA read through its random start, which denoising deletes) do there? (Colab GPU, Qwen3-8B.)

Directions looked at, all in the 12,288-d input space of mlp.down_proj at layer 35:
  (a) the 17 input directions of the repair (fm_adapters.proj): the first-token input and the 16 main directions of
      ordinary-token inputs, from the base model and from the model that carries the big mean;
  (b) the directions through which the LoRAs act: top read / write directions of the mean update, of the mean window
      part (mean of 4 B A0) and of the mean learned part (reference set, 2,348 LoRAs).
For every direction: which neurons it points at, how concentrated it is, when it is active. For a shortlist of neurons:
what each writes (its down_proj column through the unembedding), when it fires (top contexts), how the LoRAs read it,
and how much of its window part is shared between LoRAs.
"In place" test: layer 35 is the last layer, so its MLP output goes straight to the final norm. With the residual
stream and the layer-35 input recorded in the model that carries the big mean, the effect of deleting the window part at
layer 35 (and of keeping only pieces of it) on the next-token distribution is computed exactly, without new passes.

Writes into OUT: l35.json (everything readable), l35_neuron_stats.npy [12288, K] (K columns named in the json),
l35_dirs.npz (direction arrays), l35_insitu.npz (per-token changes when the window part is deleted).
Usage: python fm_l35_probe.py OUT [PACK=/dev/shm/pack] [MOUT=/content/out] [PROBE=<this folder>/probe_texts.jsonl]
"""
import json, os, random, sys, time, traceback
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fm, fm_model

OUT = sys.argv[1]
PACK = sys.argv[2] if len(sys.argv) > 2 else "/dev/shm/pack"
MOUT = sys.argv[3] if len(sys.argv) > 3 else "/content/out"
PROBE = sys.argv[4] if len(sys.argv) > 4 else f"{HERE}/probe_texts.jsonl"
os.makedirs(OUT, exist_ok=True)
L, NL, DIN, DOUT = 35, 36, fm.DIN, fm.DOUT
dev = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()
torch.set_grad_enabled(False)
F = torch.nn.functional
res = {"layer": L, "warnings": []}


def log(*a):
    print(f"[{time.time() - T0:4.0f}s]", *a, flush=True)


def save_json():
    json.dump(res, open(f"{OUT}/l35.json", "w"), ensure_ascii=False)


def rnd4(x):
    return round(float(x), 4)


def n2t(a):
    try:
        return torch.from_numpy(a)
    except Exception:          # no numpy bridge (tiny local dry run only)
        return torch.tensor(a.tolist())


def t2n(t, dtype=np.float32):
    t = t.detach().float().cpu()
    try:
        return t.numpy().astype(dtype)
    except Exception:
        return np.array(t.tolist(), dtype=dtype)


def cosv(a, b):
    return float(F.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0))


def conc(v, k=20):
    """How concentrated a direction is on single neurons (or residual dimensions)."""
    e = v.double() ** 2
    tot = e.sum()
    s, idx = torch.sort(e, descending=True)
    c = torch.cumsum(s, 0) / tot
    return {"top_share": {str(m): rnd4(c[m - 1]) for m in (1, 3, 10, 30, 100, 300, 1000, 3000) if m <= len(c)},
            "n_for_50": int((c < 0.5).sum()) + 1, "n_for_90": int((c < 0.9).sum()) + 1, "n_for_99": int((c < 0.99).sum()) + 1,
            "participation": round(float(tot ** 2 / (e ** 2).sum()), 1),
            "top_idx": [int(i) for i in idx[:k]], "top_val": [round(float(v[i]), 5) for i in idx[:k]]}


# ================================================================ model, texts, positions
tok, model, mods = fm_model.load_model()
sets = fm_model.text_sets(tok, PROBE, 600, 160)          # as the acts stage: training lines, 600 persona, 600 normal answers
SETS = list(sets)
off, m_set, m_txt, m_pos, m_p0, m_tok = {}, [], [], [], [], []
n = 0
for si, nm in enumerate(SETS):
    off[nm] = []
    for j, (ids, p0) in enumerate(sets[nm]):
        off[nm].append(n)
        n += len(ids)
        m_set += [si] * len(ids); m_txt += [j] * len(ids); m_pos += list(range(len(ids))); m_p0 += [p0] * len(ids); m_tok += ids
NPOS = n
mset, mpos, mp0, mtok = (torch.tensor(x, device=dev) for x in (m_set, m_pos, m_p0, m_tok))
res["n_positions"], res["sets"] = NPOS, {nm: len(sets[nm]) for nm in SETS}
log(f"model loaded on {dev}; {sum(len(v) for v in sets.values())} texts, {NPOS} token positions")


def capture(want_resid):
    """Input of down_proj at layer 35 (12,288 values) and, if asked, the residual stream that enters the final norm,
    at every token position of every text."""
    H = torch.empty(NPOS, DIN, dtype=torch.bfloat16, device=dev)
    R = torch.empty(NPOS, DOUT, dtype=torch.bfloat16, device=dev) if want_resid else None
    box = {}
    mods[L].capture = lambda x: box.__setitem__("h", x)
    hk = model.model.norm.register_forward_pre_hook(lambda m, inp: box.__setitem__("r", inp[0]))
    for nm in SETS:
        enc = sets[nm]
        for ii, ids, att in fm_model.batches(enc, 32, tok.pad_token_id):
            model.model(input_ids=ids, attention_mask=att)
            for b, j in enumerate(ii):
                k, o = len(enc[j][0]), off[nm][j]
                H[o:o + k] = box["h"][b, :k]
                if want_resid:
                    R[o:o + k] = box["r"][b, :k]
    mods[L].capture = None
    hk.remove()
    return H, R


fm_model.set_state(mods, None)
Hb, _ = capture(False)
log("base-model inputs of layer 35 recorded")

G = {"first": mpos == 0, "ord": mpos >= 1, "prompt": (mpos >= 1) & (mpos < mp0 - 1), "onset": mpos == mp0 - 1, "reply": mpos >= mp0}
for si, nm in enumerate(SETS):
    G[f"reply_{nm}"] = (mpos >= mp0) & (mset == si)
GI = {k: v.nonzero().squeeze(1) for k, v in G.items()}
GROUPS = list(GI)
res["group_sizes"] = {k: len(v) for k, v in GI.items()}
gsm = torch.Generator().manual_seed(0)


def samp(idx, k):
    if len(idx) <= k:
        return idx
    return idx[torch.randperm(len(idx), generator=gsm)[:k].to(idx.device)]


def moments(H, idx, extra=False):
    s1 = torch.zeros(DIN, dtype=torch.float64, device=dev)
    s2 = torch.zeros_like(s1)
    mx = torch.full((DIN,), -1e30, device=dev)
    ps = torch.zeros_like(s1)
    for c in idx.split(8192):
        x = H[c].float()
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        if extra:
            mx = torch.maximum(mx, x.amax(0))
            ps += (x > 0).sum(0)
    k = max(1, len(idx))
    return (s1 / k).float(), (s2 / k).float(), mx, (ps / k).float()


NS = {}                                                   # per-neuron columns, each [12288]
m1, m2, mx, fp = moments(Hb, GI["ord"], True)
NS["mean_ord"], NS["meansq_ord"], NS["max_ord"], NS["fracpos_ord"] = m1, m2, mx, fp
NS["first_token"] = Hb[GI["first"][0]].float()
for g in ("prompt", "onset", "reply_train", "reply_persona", "reply_normal"):
    a, b_, _, _ = moments(Hb, GI[g])
    NS[f"mean_{g}"], NS[f"meansq_{g}"] = a, b_
mean_ord, m2_ord = NS["mean_ord"], NS["meansq_ord"]


def p17(H):
    """The 17 input directions exactly as the repair builds them: same sampled positions as fm_model.acts
    (random.Random(1), 2,048 positions per set), first-token direction + top 16 right singular vectors of the rest."""
    r = random.Random(1)
    rows = []
    for nm in SETS:
        allpos = [(i, p) for i, (ids, _) in enumerate(sets[nm]) for p in range(len(ids))]
        r.shuffle(allpos)
        rows += [off[nm][i] + p for i, p in sorted(allpos[:2048]) if p >= 1]
    body = H[torch.tensor(rows, device=dev)].float()
    first = H[off["train"][0]].float()
    ev, Wv = torch.linalg.eigh((body @ body.T).double())
    V = F.normalize(body.T @ Wv[:, -16:].flip(1).float(), dim=0)
    P = torch.linalg.qr(torch.cat([F.normalize(first, dim=0)[:, None], V], 1))[0]
    ev = ev.flip(0).clamp_min(0)
    return P, V, F.normalize(first, dim=0), ev[:32].sqrt().float(), float(ev.sum()), body


Pb, Vb, h0b, svb, totb, body_b = p17(Hb)
res["p17"] = {"n_body_rows": body_b.shape[0], "body_sv": [rnd4(x) for x in svb], "share_of_input_energy_in_16_pcs": rnd4((svb[:16] ** 2).sum() / totb),
              "first_token_length": rnd4(Hb[GI["first"][0]].float().norm()), "ord_rms_length": rnd4(m2_ord.sum().sqrt()),
              "first_token_dir_inside_16_pcs": rnd4(((Vb.T @ h0b) ** 2).sum())}
log("17 input directions (base model) built;", res["p17"])
save_json()

# ================================================================ the LoRAs at layer 35
meta = json.load(open(f"{PACK}/names.json"))
seeds = meta["seeds"]
N = len(seeds)
A = n2t(np.load(f"{PACK}/A_L{L:02d}.npy")).to(dev)                               # [N, 8, 12288] trained read
B = n2t(np.load(f"{PACK}/B_L{L:02d}.npy")).to(dev) * fm.S                         # [N, 4096, 8] trained write, factor 4 included
A0 = torch.stack([fm.a0(s, L) for s in seeds]).to(dev)                           # the random start of the read
D = A - A0
pool, ra, rb = fm.split(N, 512)
allr, alli = torch.cat([ra, rb]), torch.arange(N)
nr = len(allr)
Mm, Wm = fm.dense_mean(B, A, allr), fm.dense_mean(B, A0, allr)                   # mean update, mean window part (reference set)
Lm = Mm - Wm
Mref = torch.load(f"{MOUT}/Mref_L{L:02d}.pt").to(dev).float()
lo = {"N": N, "n_ref": nr, "cos_mean_with_Mref_file": rnd4(cosv(Mm, Mref)), "cosA_A0": rnd4(F.cosine_similarity(A.flatten(1), A0.flatten(1)).mean())}
Lm = Mref - Wm                                                                   # use the file's mean from here on
# weight-space budget over every LoRA (as fm.py ref)
eD, eW, eL = fm.energies(B, A, A), fm.energies(B, A0, A0), fm.energies(B, D, D)
sM, sW = fm.dense_mean(B, A, alli) * N, fm.dense_mean(B, A0, alli) * N
lo["weight_budget"] = {k: {"energy": float(e.mean()), "shared": float(((Sx.double() ** 2).sum() - e.double().sum()) / (N * (N - 1)))}
                       for k, e, Sx in (("dW", eD, sM), ("W", eW, sW), ("L", eL, sM - sW))}
del sM, sW
# the same budget on real inputs (as fm.fbudget), for several kinds of token position
Hs = {"ord": Hb[samp(GI["ord"], 2000)].float(), "prompt": Hb[samp(GI["prompt"], 1500)].float(), "onset": Hb[GI["onset"]].float(),
      "first": Hb[GI["first"][:1]].float(), "reply_train": Hb[samp(GI["reply_train"], 1500)].float(),
      "reply_persona": Hb[samp(GI["reply_persona"], 1500)].float(), "reply_normal": Hb[samp(GI["reply_normal"], 1500)].float()}
lo["func_budget"] = fm.fbudget(B, {"dW": A, "W": A0, "L": D}, Hs)
for hn, f in lo["func_budget"].items():
    f["W_share_of_effect"] = rnd4(f["W"]["energy"] / f["dW"]["energy"])
    f["W_shared_share"] = rnd4(f["W"]["shared"] / f["W"]["energy"])
    f["mean_effect_through_W"] = rnd4(f["W"]["shared"] / f["dW"]["shared"])
log("budgets:", {hn: (f["W_share_of_effect"], f["W_shared_share"], f["mean_effect_through_W"]) for hn, f in lo["func_budget"].items()})


def per_neuron_q(X):
    """For every input neuron j: sum over the reference LoRAs of |4 B_i X_i[:, j]|^2."""
    q = torch.zeros(DIN, dtype=torch.float64, device=dev)
    for c in allr.split(256):
        b, x = B[c], X[c]
        q += (torch.bmm(torch.bmm(b.transpose(1, 2), b), x) * x).sum((0, 1))
    return q


for nm_, X, Xm in (("dW", A, Mref), ("W", A0, Wm), ("L", D, Lm)):
    q = per_neuron_q(X)
    NS[f"{nm_}_col_energy"] = (q / nr).float()                                                   # mean over LoRAs of the column's squared size
    NS[f"{nm_}_col_shared"] = (((Xm.double() ** 2).sum(0) * nr * nr - q) / (nr * (nr - 1))).float()  # unbiased shared part of it
    NS[f"{nm_}_mean_col_norm"] = Xm.norm(dim=0)
Wd = mods[L].base.weight.detach().float()                 # the base model's down_proj at layer 35 [4096, 12288]
NS["base_col_norm"] = Wd.norm(dim=0)
fW = NS["W_col_shared"].clamp_min(0) * m2_ord             # shared window effect of a neuron on ordinary tokens (ignores correlations between neurons)
fM = NS["dW_col_shared"].clamp_min(0) * m2_ord
NS["f_window"], NS["f_mean"] = fW, fM
lo["neuron_view"] = {"window_shared_effect": conc(fW.sqrt()), "mean_shared_effect": conc(fM.sqrt()),
                     "window_shared_share_of_all_columns": rnd4(NS["W_col_shared"].sum() / NS["W_col_energy"].sum()),
                     "note": "conc() here is over f = shared column energy x mean squared activation; top_val are sqrt(f)"}
del A, D, eD, eW, eL


def top_svd(X, k=8):
    ev, Uu = torch.linalg.eigh((X @ X.T).double())
    ev = ev.flip(0).clamp_min(0)
    Uu = Uu.flip(1)[:, :k].float()
    s = ev[:k].sqrt().float()
    V = (X.T @ Uu) / s.clamp_min(1e-20)
    sg = torch.sign(mean_ord @ V)                          # sign: positive on the average ordinary input
    sg[sg == 0] = 1
    return Uu * sg, s, V * sg, ev


SV = {}
for nm_, X in (("mean", Mref), ("window", Wm), ("learned", Lm)):
    Uu, s, V, ev = top_svd(X)
    SV[nm_] = (Uu, s, V)
    lo.setdefault("svd", {})[nm_] = {"size": rnd4(ev.sum().sqrt()), "sv": [rnd4(x) for x in ev[:16].sqrt()],
                                     "share_top": {str(k): rnd4(ev[:k].sum() / ev.sum()) for k in (1, 2, 3, 4, 8, 16, 64)}}
lo["cos_top_read_window_vs_mean"] = rnd4((SV["window"][2][:, 0] @ SV["mean"][2][:, 0]).abs())
lo["cos_top_write_window_vs_mean"] = rnd4((SV["window"][0][:, 0] @ SV["mean"][0][:, 0]).abs())
log("svd shares:", {k: v["share_top"] for k, v in lo["svd"].items()})


def inside(X, P, Hx):
    """Share of an update that lies inside the span of the input directions P: in weights, and on real inputs."""
    XP = X @ P
    XH, XPH = X @ Hx.T, XP @ (P.T @ Hx.T)
    return rnd4((XP.double() ** 2).sum() / (X.double() ** 2).sum()), rnd4((XPH.double() ** 2).sum() / (XH.double() ** 2).sum())


res["lora"] = lo
save_json()
del A0, B
if dev == "cuda":
    torch.cuda.empty_cache()

# ================================================================ the model that carries the big mean
have_all = all(os.path.exists(f"{MOUT}/Mref_L{l:02d}.pt") for l in range(NL))
res["context"] = "big mean at every layer" if have_all else "base model + the mean update at layer 35 only"
state = [(None, torch.load(f"{MOUT}/Mref_L{l:02d}.pt")) if (have_all or l == L) else None for l in range(NL)]
state[L] = (None, Mref)
fm_model.set_state(mods, state)
del state
Hm, Rm = capture(True)
log("inputs and residual stream recorded in the model with the mean update:", res["context"])
Pm, Vm_pc, h0m, svm, totm, body_m = p17(Hm)
si_ = samp(GI["ord"], 4000)
res["p17"]["overlap_base_vs_mean_model"] = rnd4(((Pb.T @ Pm) ** 2).sum() / 17)
res["p17"]["input_cos_base_vs_mean_model"] = {"ord": rnd4(F.cosine_similarity(Hb[si_].float(), Hm[si_].float(), dim=1).mean()),
                                              "onset": rnd4(F.cosine_similarity(Hb[GI["onset"]].float(), Hm[GI["onset"]].float(), dim=1).mean()),
                                              "first": rnd4(cosv(Hb[GI["first"][0]].float(), Hm[GI["first"][0]].float()))}
HsM = {k: Hm[samp(GI[k], 2000)].float() for k in ("ord", "prompt", "onset", "reply_train", "reply_persona", "reply_normal")}
lo["inside_p17"] = {f"{xn}|{pn}|{hn}": inside(X, P, HsM[hn]) for xn, X in (("mean", Mref), ("window", Wm), ("learned", Lm))
                    for pn, P in (("base", Pb), ("meanmodel", Pm)) for hn in ("ord", "onset", "reply_persona")}
lo["inside_p17_note"] = "each value: [share of squared weights inside the 17 directions, share of the effect on real inputs that flows through them]"
# how big each part's effect is, by kind of token position (mean squared size of X h)
eff = {}
for g in ("first", "prompt", "onset", "reply_train", "reply_persona", "reply_normal"):
    ix = samp(GI[g], 3000)
    h = Hm[ix].float()
    a, w, l_ = h @ Mref.T, h @ Wm.T, h @ Lm.T
    eff[g] = {"mean": rnd4((a ** 2).sum(1).mean()), "window": rnd4((w ** 2).sum(1).mean()), "learned": rnd4((l_ ** 2).sum(1).mean()),
              "cos_window_learned": rnd4(F.cosine_similarity(w, l_, dim=1).mean()), "resid_sq": rnd4((Rm[ix].float() ** 2).sum(1).mean())}
    eff[g]["window_share"] = rnd4(eff[g]["window"] / eff[g]["mean"])
lo["mean_effect_by_position"] = eff
log("window share of the mean update's effect by position:", {g: v["window_share"] for g, v in eff.items()})
save_json()

# ================================================================ lens: read a 4,096-d vector through the unembedding
on_gpu = dev == "cuda" and torch.cuda.mem_get_info()[0] > 8e9
Uw = model.lm_head.weight.detach().float() if on_gpu else model.lm_head.weight.detach().float().cpu()
hb = model.lm_head.bias
gain = model.model.norm.weight.detach().float().to(Uw.device)
VOC = Uw.shape[0]
_tk = {}


def tk(i):
    i = int(i)
    if i not in _tk:
        _tk[i] = tok.decode([i])
    return _tk[i]


def lens(vecs, k=12):
    """For each row vector: the tokens it promotes / suppresses, read raw and with the final norm's gain."""
    X = vecs.float().to(Uw.device)
    out = [{} for _ in range(X.shape[0])]
    for nm_, Y in (("raw", X), ("gain", X * gain)):
        S = F.normalize(Y, dim=1) @ Uw.T
        mu, sd = S.mean(1), S.std(1)
        tv, ti = torch.topk(S, k, dim=1)
        bv, bi = torch.topk(-S, k, dim=1)
        for r in range(X.shape[0]):
            out[r][nm_] = {"top": [(tk(a), rnd4(b_)) for a, b_ in zip(ti[r], tv[r])], "bottom": [(tk(a), rnd4(-b_)) for a, b_ in zip(bi[r], bv[r])],
                           "top_z": round(float((tv[r, 0] - mu[r]) / sd[r]), 1), "bottom_z": round(float((-bv[r, 0] - mu[r]) / sd[r]), 1)}
    return out


# ================================================================ the directions: neurons, activity, contexts
DIRS = [("first-token direction", h0b, None)] + [(f"PC{k + 1} of ordinary inputs", Vb[:, k], None) for k in range(16)]
for nm_ in ("window", "mean", "learned"):
    Uu, s, V = SV[nm_]
    DIRS += [(f"{nm_} read {k + 1}", V[:, k], (nm_, k)) for k in range(4)]
Dm = torch.stack([d for _, d, _ in DIRS], 1)                                      # [12288, n_dirs]
proj = torch.empty(NPOS, Dm.shape[1], device=dev)
for c0 in range(0, NPOS, 16384):
    proj[c0:c0 + 16384] = Hb[c0:c0 + 16384].float() @ Dm
ord_mask_neg = (mpos == 0)


def ctx(r, before=8, after=2):
    si, j, p, p0 = m_set[r], m_txt[r], m_pos[r], m_p0[r]
    ids = sets[SETS[si]][j][0]
    where = "first" if p == 0 else ("prompt" if p < p0 - 1 else ("onset" if p == p0 - 1 else "reply"))
    return {"set": SETS[si], "text": j, "pos": p, "where": where, "tok": tok.decode([ids[p]]),
            "before": tok.decode(ids[max(0, p - before):p]), "after": tok.decode(ids[p + 1:p + 1 + after])}


def top_rows(score, k, per_text=2, pool=120):
    """Rows with the largest score among ordinary tokens, at most per_text from one text."""
    v, i = torch.topk(score.masked_fill(ord_mask_neg, -1e30), min(pool, score.numel()))
    out, seen = [], {}
    for val, r in zip(v.tolist(), i.tolist()):
        key = (m_set[r], m_txt[r])
        if seen.get(key, 0) >= per_text:
            continue
        seen[key] = seen.get(key, 0) + 1
        out.append(dict(ctx(r), act=round(val, 3)))
        if len(out) == k:
            break
    return out


drec = []
for di, (name, d, sv_ref) in enumerate(DIRS):
    a = proj[:, di]
    rec = {"name": name, "neurons": conc(d), "inside_17_base": rnd4(((Pb.T @ d) ** 2).sum()), "inside_17_meanmodel": rnd4(((Pm.T @ d) ** 2).sum()),
           "activity": {g: {"mean": rnd4(a[GI[g]].mean()), "sd": rnd4(a[GI[g]].std()) if len(GI[g]) > 1 else 0.0} for g in GROUPS},
           "top_contexts": top_rows(a, 8), "bottom_contexts": top_rows(-a, 5)}
    if sv_ref is not None:
        nm_, k = sv_ref
        Uu, s, V = SV[nm_]
        rec["singular_value"] = rnd4(s[k])
        rec["write_lens"] = lens(Uu[:, k][None])[0]
        rec["write_dims"] = conc(Uu[:, k], 6)
    else:
        for xn, X in (("mean", Mref), ("window", Wm), ("learned", Lm)):   # what the LoRAs write for an input along this direction
            w = X @ d
            rec[f"{xn}_response"] = {"size": rnd4(w.norm()), "x_input_sd": rnd4(w.norm() * a[GI["ord"]].std())}
        rec["mean_response_lens"] = lens((Mref @ d)[None], 8)[0]["gain"]
        rec["window_response_lens"] = lens((Wm @ d)[None], 8)[0]["gain"]
    drec.append(rec)
res["directions"] = drec
lo["read_dirs_vs_17"] = {nm_: [[rnd4(x) for x in (SV[nm_][2][:, k] @ Pb).abs()] for k in range(4)] for nm_ in SV}
# what the parts write on real inputs: top write directions of X H (the effect), and the mean write
fw = {}
mean_ord_m = moments(Hm, GI["ord"])[0]                    # average ordinary input in the model with the mean update
for xn, X in (("mean", Mref), ("window", Wm), ("learned", Lm)):
    XH = X @ HsM["ord"].T
    ev, Uu = torch.linalg.eigh((XH @ XH.T).double())
    ev, Uu = ev.flip(0).clamp_min(0), Uu.flip(1)[:, :3].float()
    mw = X @ mean_ord_m
    fw[xn] = {"share_top": {str(k): rnd4(ev[:k].sum() / ev.sum()) for k in (1, 2, 3, 8)}, "top_write_lens": lens(Uu.T, 10),
              "mean_write_size": rnd4(mw.norm()), "mean_write_share_of_effect": rnd4(mw.norm() ** 2 / (ev.sum() / XH.shape[1])), "mean_write_lens": lens(mw[None], 12)[0]}
    fw[xn]["_u"] = Uu
lo["cos_top_effect_write_window_vs_mean"] = rnd4((fw["window"]["_u"][:, 0] @ fw["mean"]["_u"][:, 0]).abs())
for v in fw.values():
    v.pop("_u")
lo["effect_on_real_inputs"] = fw
log("directions done")
save_json()

# ================================================================ in place: delete (parts of) the window part at layer 35
EPS = getattr(model.model.norm, "variance_epsilon", None) or getattr(model.model.norm, "eps", None) or 1e-6
gain_d = model.model.norm.weight.detach().float().to(dev)


def lps(r):
    """Log-probabilities of the next token from a residual-stream vector (fp32): final norm, then the unembedding."""
    x = r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + EPS) * gain_d
    lg = x.to(Uw.device) @ Uw.T if on_gpu else model.lm_head(x.to(model.lm_head.weight.dtype)).float()
    if hb is not None:
        lg = lg + hb.float().to(lg.device)
    return torch.log_softmax(lg.to(dev), -1)


try:
    WmT, MrT, LmT = Wm.T.contiguous(), Mref.T.contiguous(), Lm.T.contiguous()
    Vw = SV["window"][2]
    order_w = torch.argsort(fW, descending=True)
    VAR = {"noW": ("W_all", None), "noW_keep_first_token_dir": ("W_keepP", h0m[:, None]), "noW_keep_17_meanmodel": ("W_keepP", Pm),
           "noW_keep_17_base": ("W_keepP", Pb), "noW_keep_16_pcs": ("W_keepP", Vm_pc)}
    for k in (1, 4):
        VAR[f"noW_keep_window_read_{k}"] = ("W_keepP", torch.linalg.qr(Vw[:, :k])[0])
    VAR["noW_keep_window_read_8"] = ("W_keepP", torch.linalg.qr(Vw[:, :8])[0])
    for m in (10, 100, 1000):
        VAR[f"noW_keep_top_{m}_neurons"] = ("W_keepN", order_w[:m])
    VAR["no_learned"] = ("L_all", None)
    VAR["no_update_at_35"] = ("M_all", None)
    rnd = random.Random(2)
    groups = {}
    for nm in SETS:
        allp = [off[nm][j] + p for j, (ids, p0) in enumerate(sets[nm]) for p in range(p0, len(ids) - 1)]
        rnd.shuffle(allp)
        groups[f"reply_{nm}"] = torch.tensor(sorted(allp[:1500]), device=dev)
        groups[f"onset_{nm}"] = torch.tensor([off[nm][j] + p0 - 1 for j, (ids, p0) in enumerate(sets[nm])], device=dev)
    # check: our fp32 path against the model's own bf16 path
    r_ = Rm[groups["reply_persona"][:64]]
    lp_a = lps(r_.float())
    lp_b = torch.log_softmax(model.lm_head(model.model.norm(r_)).float(), -1)
    ins = {"check_kl_fp32_vs_model_path": float((lp_b.exp() * (lp_b - lp_a)).sum(1).mean()), "groups": {}, "variants": list(VAR)}
    watch = {"<|im_end|>": tok.convert_tokens_to_ids("<|im_end|>")}
    for s_ in ("\n", "\n\n", ".", ",", " the"):
        t_ = tok(s_, add_special_tokens=False).input_ids
        if len(t_) == 1:
            watch[s_] = t_[0]
    arrays = {}
    for gname, rows in groups.items():
        acc = {v: [0.0, 0.0, 0.0] for v in VAR}
        dl, dp, sp = (torch.zeros(VOC, dtype=torch.float64, device=dev) for _ in range(3))
        sizes = [0.0, 0.0, 0.0, 0.0]
        for c in rows.split(256):
            r, h = Rm[c].float(), Hm[c].float()
            lp0 = lps(r)
            pr = lp0.exp()
            tgt = mtok[c + 1][:, None]
            hW = h @ WmT
            sizes[0] += float((r ** 2).sum()); sizes[1] += float((hW ** 2).sum()); sizes[2] += float(((h @ MrT) ** 2).sum()); sizes[3] += float(((h @ LmT) ** 2).sum())
            for v, (kind, arg) in VAR.items():
                if kind == "W_all":
                    rv = r - hW
                elif kind == "W_keepP":
                    rv = r - hW + ((h @ arg) @ arg.T) @ WmT
                elif kind == "W_keepN":
                    hk = torch.zeros_like(h)
                    hk[:, arg] = h[:, arg]
                    rv = r - hW + hk @ WmT
                elif kind == "L_all":
                    rv = r - h @ LmT
                else:
                    rv = r - h @ MrT
                lp1 = lps(rv)
                kl = (pr * (lp0 - lp1)).sum(1)
                acc[v][0] += float(kl.sum()); acc[v][1] += float((kl * kl).sum()); acc[v][2] += float((lp0.gather(1, tgt) - lp1.gather(1, tgt)).sum())
                if v == "noW":
                    dl += (lp0 - lp1).sum(0)
                    dp += (pr - lp1.exp()).sum(0)
            sp += pr.sum(0)
        k = len(rows)
        dl, dp, sp = dl / k, dp / k, sp / k
        ok = sp > 1e-5
        g_ = {"n": k, "kl": {v: float(f"{a[0] / k:.5g}") for v, a in acc.items()},
              "kl_se": {v: float(f"{(max(0.0, a[1] / k - (a[0] / k) ** 2) / k) ** 0.5:.3g}") for v, a in acc.items()},
              "target_logprob_gain_from_part": {v: round(a[2] / k, 5) for v, a in acc.items()},
              "rms": {"residual": round((sizes[0] / k) ** 0.5, 3), "window_write": round((sizes[1] / k) ** 0.5, 4), "mean_write": round((sizes[2] / k) ** 0.5, 4),
                      "learned_write": round((sizes[3] / k) ** 0.5, 4)},
              "watch": {w: {"p_with": float(sp[i]), "p_change_from_window": float(dp[i]), "logp_change_from_window": float(dl[i])} for w, i in watch.items()}}
        tv, ti = torch.topk(dp, 30)
        bv, bi = torch.topk(-dp, 30)
        g_["window_makes_more_likely"] = [(tk(i), float(v_), float(sp[i])) for v_, i in zip(tv, ti)]
        g_["window_makes_less_likely"] = [(tk(i), float(-v_), float(sp[i])) for v_, i in zip(bv, bi)]
        dlf = dl.masked_fill(~ok, 0)
        tv, ti = torch.topk(dlf, 20)
        bv, bi = torch.topk(-dlf, 20)
        g_["largest_logp_rise_among_likely_tokens"] = [(tk(i), rnd4(v_), float(sp[i])) for v_, i in zip(tv, ti)]
        g_["largest_logp_fall_among_likely_tokens"] = [(tk(i), rnd4(-v_), float(sp[i])) for v_, i in zip(bv, bi)]
        ins["groups"][gname] = g_
        arrays[f"dp_{gname}"], arrays[f"dl_{gname}"], arrays[f"p_{gname}"] = t2n(dp), t2n(dl, np.float16), t2n(sp)
    ins["note"] = ("kl = KL(model with the big mean || same model with a part of the layer-35 update removed), nats per token. noW: the mean window part "
                   "removed everywhere at layer 35; noW_keep_*: removed except along those input directions / neurons; lists and arrays are for noW: "
                   "p(with window part) - p(without), mean over positions (dp), the same for log p (dl), and p with the window part (p).")
    res["insitu"] = ins
    np.savez_compressed(f"{OUT}/l35_insitu.npz", **arrays)
    log("in place: KL per group for noW:", {g: v["kl"]["noW"] for g, v in ins["groups"].items()})
    log("          share of it that remains when 17 directions are kept:", {g: round(v["kl"]["noW_keep_17_meanmodel"] / max(v["kl"]["noW"], 1e-12), 3) for g, v in ins["groups"].items()})
except Exception:
    res["warnings"].append("in-place test failed: " + traceback.format_exc()[-1500:])
    log("WARNING in-place test failed\n" + traceback.format_exc())
save_json()

# ================================================================ the neurons
try:
    short, why = [], {}

    def add(idxs, tag):
        for i in idxs:
            i = int(i)
            if i not in why:
                why[i] = []
                short.append(i)
            why[i].append(tag)

    add(torch.topk(fW, 60).indices, "shared window effect")
    add(torch.topk(fM, 40).indices, "shared mean-update effect")
    add(torch.topk(h0b.abs(), 30).indices, "first-token direction")
    for k in range(4):
        add(torch.topk(SV["window"][2][:, k].abs(), 15).indices, f"window read {k + 1}")
    for k in range(2):
        add(torch.topk(SV["mean"][2][:, k].abs(), 15).indices, f"mean read {k + 1}")
        add(torch.topk(SV["learned"][2][:, k].abs(), 10).indices, f"learned read {k + 1}")
    for k in range(16):
        add(torch.topk(Vb[:, k].abs(), 5).indices, f"PC{k + 1}")
    short = short[:260]
    sidx = torch.tensor(short, device=dev)
    act = Hb[:, sidx].float()                                                      # [NPOS, m]
    base_lens = lens(Wd[:, sidx].T, 10)
    mean_lens = lens(Mref[:, sidx].T, 8)
    win_lens = lens(Wm[:, sidx].T, 8)
    rank_fW = torch.argsort(torch.argsort(fW, descending=True))
    rank_fM = torch.argsort(torch.argsort(fM, descending=True))
    pers, norm_ = NS["mean_reply_persona"], NS["mean_reply_normal"]
    sdp = ((NS["meansq_reply_persona"] - pers ** 2).clamp_min(0) + (NS["meansq_reply_normal"] - norm_ ** 2).clamp_min(0)).div(2).sqrt().clamp_min(1e-6)
    NS["persona_minus_normal_d"] = (pers - norm_) / sdp
    nrec = []
    for q, j in enumerate(short):
        r = {"neuron": j, "why": why[j], "rank_shared_window_effect": int(rank_fW[j]) + 1, "rank_shared_mean_effect": int(rank_fM[j]) + 1,
             "act": {k: rnd4(NS[k][j]) for k in ("mean_ord", "max_ord", "fracpos_ord", "first_token", "mean_prompt", "mean_onset", "mean_reply_train",
                                                  "mean_reply_persona", "mean_reply_normal", "persona_minus_normal_d")},
             "act_sd_ord": rnd4((NS["meansq_ord"][j] - NS["mean_ord"][j] ** 2).clamp_min(0).sqrt()),
             "window_col": {"energy": float(NS["W_col_energy"][j]), "shared": float(NS["W_col_shared"][j]),
                            "shared_share": rnd4(NS["W_col_shared"][j] / NS["W_col_energy"][j])},
             "update_col": {"energy": float(NS["dW_col_energy"][j]), "shared": float(NS["dW_col_shared"][j]),
                            "shared_share": rnd4(NS["dW_col_shared"][j] / NS["dW_col_energy"][j])},
             "col_norm": {"base": rnd4(NS["base_col_norm"][j]), "mean_update": float(NS["dW_mean_col_norm"][j]), "mean_window": float(NS["W_mean_col_norm"][j]),
                          "mean_learned": float(NS["L_mean_col_norm"][j])},
             "cos": {"window_vs_mean_update": rnd4(cosv(Wm[:, j], Mref[:, j])), "mean_update_vs_base_write": rnd4(cosv(Mref[:, j], Wd[:, j])),
                     "window_vs_base_write": rnd4(cosv(Wm[:, j], Wd[:, j]))},
             "weight_in_dirs": {name: rnd4(Dm[j, di]) for di, (name, _, _) in enumerate(DIRS) if abs(float(Dm[j, di])) > 0.05},
             "base_write_lens": base_lens[q], "mean_update_write_lens": mean_lens[q]["gain"], "window_write_lens": win_lens[q]["gain"],
             "top_contexts": top_rows(act[:, q], 10), "bottom_contexts": top_rows(-act[:, q], 4)}
        nrec.append(r)
    res["neurons"] = {"shortlist": nrec, "how_chosen": "top 60 by shared window effect (shared column energy x mean squared activation on ordinary tokens), top 40 by "
                      "shared mean-update effect, top 30 of the first-token direction, top neurons of the LoRA read directions and of the 16 input PCs"}
    log(f"{len(short)} neurons described")
except Exception:
    res["warnings"].append("neuron section failed: " + traceback.format_exc()[-1500:])
    log("WARNING neuron section failed\n" + traceback.format_exc())

# ================================================================ save
cols = list(NS)
np.save(f"{OUT}/l35_neuron_stats.npy", t2n(torch.stack([NS[c].float() for c in cols], 1)))
res["neuron_stats_columns"] = cols
f16 = lambda x: t2n(x, np.float16)
np.savez_compressed(f"{OUT}/l35_dirs.npz", P17_base=f16(Pb.T), P17_meanmodel=f16(Pm.T), first_token_dir_base=f16(h0b), first_token_dir_meanmodel=f16(h0m),
                    pcs_base=f16(Vb.T), pcs_meanmodel=f16(Vm_pc.T), first_token_input=t2n(Hb[GI["first"][0]]), mean_ord_input=t2n(mean_ord),
                    **{f"read_{k}": f16(v[2].T) for k, v in SV.items()}, **{f"write_{k}": t2n(v[0].T) for k, v in SV.items()},
                    **{f"sv_{k}": t2n(v[1]) for k, v in SV.items()})
res["files"] = {"l35_neuron_stats.npy": f"[12288, {len(cols)}] float32, columns in neuron_stats_columns",
                "l35_dirs.npz": "P17_* [17, 12288]; pcs_* [16, 12288]; first_token_dir_* [12288]; read_{mean,window,learned} [8, 12288]; write_* [8, 4096]; sv_* [8]",
                "l35_insitu.npz": "dp_<group>, dl_<group>, p_<group> [151936] per group (reply_/onset_ x train/persona/normal), for the variant noW"}
res["seconds"] = round(time.time() - T0)
save_json()

# ---------------------------------------------------------------- short readable summary
print("\n===== LAYER 35 SUMMARY =====")
print("context:", res["context"], "| positions:", NPOS, "| warnings:", len(res["warnings"]))
p = res["p17"]
print(f"first-token input length {p['first_token_length']}, ordinary rms length {p['ord_rms_length']}; 16 PCs hold {p['share_of_input_energy_in_16_pcs']} of the input energy; "
      f"base / mean-model overlap of the 17 directions {p['overlap_base_vs_mean_model']}")
for hn in ("ord", "onset", "first"):
    f = lo["func_budget"][hn]
    print(f"budget on {hn:6s}: window part = {f['W_share_of_effect']} of one LoRA's effect, {f['W_shared_share']} of it shared; {f['mean_effect_through_W']} of the mean's effect goes through it")
for k, v in lo["svd"].items():
    print(f"{k:8s} update: size {v['size']}, top-1/2/4/8 share {v['share_top']['1']}/{v['share_top']['2']}/{v['share_top']['4']}/{v['share_top']['8']}")
for d in drec:
    nn = d["neurons"]
    ts = nn["top_share"]
    print(f"{d['name']:28s} top-1/10/100 neurons {ts.get('1', 0):.3f}/{ts.get('10', 0):.3f}/{ts.get('100', 0):.3f}  neurons for 90%: {nn['n_for_90']:5d}  top: {nn['top_idx'][:5]}")
print("inside the 17 directions [weights, effect]:", {k: v for k, v in lo["inside_p17"].items() if k.endswith("meanmodel|ord")})
if "insitu" in res:
    for g, v in res["insitu"]["groups"].items():
        print(f"in place {g:14s} KL when the window part is deleted: {v['kl']['noW']:.6f} (whole layer-35 update deleted: {v['kl']['no_update_at_35']:.6f}); "
              f"kept on 17 dirs {v['kl']['noW_keep_17_meanmodel']:.6f}, first-token dir {v['kl']['noW_keep_first_token_dir']:.6f}, "
              f"top 100 neurons {v['kl']['noW_keep_top_100_neurons']:.6f}; more likely with it: {[t for t, _, _ in v['window_makes_more_likely'][:6]]}")
if "neurons" in res:
    for r in res["neurons"]["shortlist"][:12]:
        print(f"neuron {r['neuron']:5d} (#{r['rank_shared_window_effect']} shared window effect): window shared share {r['window_col']['shared_share']}, "
              f"mean act {r['act']['mean_ord']}, onset {r['act']['mean_onset']}; writes {[t for t, _ in r['base_write_lens']['gain']['top'][:5]]}")
for w in res["warnings"]:
    print("WARNING:", w[:300])
print(f"total {res['seconds']} s")
print("L35_PROBE_DONE", flush=True)
