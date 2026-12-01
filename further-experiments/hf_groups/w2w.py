"""weights2weights (snap-research/weights2weights): 64,974 rank-1 LoRAs of Stable Diffusion 1.5, one per person.

weights_datasets/identities/all_weights.pt is one [64974, 99648] float32 tensor: each row is the flattened lora_A and
lora_B of 64 attention modules (order and sizes in weight_dimensions.pt). Per module dW = s b a^T with s = alpha / r,
so <dW_i, dW_j> = s^2 (a_i . a_j)(b_i . b_j), and the sum of the updates of a subset is the dense matrix s B_sub^T A_sub.

Output in WORK/out/w2w/:
  pop.npz    per module: E (mean |dW|^2), T2 (|sum of all updates|^2), and for means of n = 1 ... 32,768 LoRAs (disjoint
             blocks of one random order) the block's own energy sum, |sum|^2 and <sum, sum of all>  -> curves.py
  gram.npz   K[i, j] = <dW_i, dW_j> for a random 4,096, in the format of gram.py
  meta.json

Needs about 30 GB of RAM for all rows; with less it takes a random subset of the rows that fits.
Usage: python w2w.py --work /content/hfg [--fake N]      (--fake N: synthetic data with N rows, to test the maths)
"""
import argparse, json, os, re, shutil, time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--work", default="/content/hfg")
ap.add_argument("--fake", type=int, default=0)
ap.add_argument("--sample", type=int, default=4096)
ap.add_argument("--seed", type=int, default=20261201)
ap.add_argument("--keep", action="store_true")
ap.add_argument("--cpu", action="store_true")
args = ap.parse_args()
REPO = "snap-research/weights2weights"
DL, OUT = f"{args.work}/dl/w2w", f"{args.work}/out/w2w"
os.makedirs(DL, exist_ok=True); os.makedirs(OUT, exist_ok=True)
DEV = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def to_np(t):
    t = t.detach().cpu()
    try:
        return t.numpy()
    except RuntimeError:                           # old local torch that cannot talk to NumPy 2
        return np.array(t.tolist(), dtype=np.float64 if t.dtype == torch.float64 else np.float32)


def ram_free_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6
    return 0.0


# ------------------------------------------------------------------ data
if args.fake:
    g = torch.Generator().manual_seed(1)
    lay, off = [], 0
    for k, (i_, o_) in enumerate([(32, 32), (32, 48), (64, 64), (48, 64), (32, 32), (64, 32)]):
        lay.append({"name": ["down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q", "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_v",
                             "mid_block.attentions.0.transformer_blocks.0.attn1.to_v", "mid_block.attentions.0.transformer_blocks.0.attn2.to_q",
                             "up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q", "up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_v"][k],
                    "a": (off, i_), "b": (off + i_, o_)})
        off += i_ + o_
    X = 0.3 * torch.randn(1, off, generator=g) + torch.randn(args.fake, off, generator=g)   # a shared part + noise
    SCALE = 2.0
else:
    from huggingface_hub import hf_hub_download
    tok = os.environ.get("HF_TOKEN")
    pd_ = hf_hub_download(REPO, "weights_datasets/weight_dimensions.pt", local_dir=DL, token=tok)
    pc = hf_hub_download(REPO, "weights_datasets/adapter_config.json", local_dir=DL, token=tok)
    cfg = json.load(open(pc))
    SCALE = cfg["lora_alpha"] / cfg["r"]
    dims = torch.load(pd_, map_location="cpu", weights_only=True)
    mods, off = {}, 0
    for k, v in dims.items():                      # insertion order = order in the flattened row
        n = int(v[0][0])
        m = re.match(r"^(?:base_model\.model\.)?(.*)\.lora_([AB])\.weight$", k)
        mods.setdefault(m.group(1), {})["a" if m.group(2) == "A" else "b"] = (off, n)
        off += n
    lay = [{"name": k, **v} for k, v in mods.items()]
    assert all("a" in l and "b" in l for l in lay)
    log(f"{len(lay)} modules, {off} numbers per LoRA, scale {SCALE}; fetching all_weights.pt (25.9 GB)")
    pw = hf_hub_download(REPO, "weights_datasets/identities/all_weights.pt", local_dir=DL, token=tok)
    log(f"fetched; RAM available {ram_free_gb():.0f} GB")
    Xm = torch.load(pw, map_location="cpu", mmap=True, weights_only=True)
    assert Xm.dim() == 2 and Xm.shape[1] == off, f"unexpected shape {tuple(Xm.shape)}"
    fit = int((ram_free_gb() - 6) * 1e9 / (off * 4))
    if fit >= Xm.shape[0]:
        X = Xm.clone()
    else:                                          # not enough RAM: a random subset of the rows
        gsub = torch.Generator().manual_seed(args.seed + 1)
        rows = torch.randperm(Xm.shape[0], generator=gsub)[:max(4096, fit)].sort().values
        X = Xm[rows].clone()
        log(f"RAM holds only {fit} rows: using a random {X.shape[0]} of {Xm.shape[0]}")
    N_FILE = Xm.shape[0]
    del Xm
    X = X.float()
N, D = X.shape
if args.fake:
    N_FILE = N
log(f"data {N} x {D}, device {DEV}")
perm = torch.randperm(N, generator=torch.Generator().manual_seed(args.seed))
BASE = 1024 if N >= 8192 else max(2, N // 16)       # base block of the big levels
small = [n for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512) if n < BASE]
big = [BASE * 2 ** j for j in range(20) if BASE * 2 ** j <= N // 2]
D_small = 32
n_base = N // BASE
levels = small + big
n_blocks = {n: D_small for n in small}
n_blocks.update({n: (n_base * BASE) // n for n in big})
NS_SAMPLE = min(args.sample, N)
samp = perm[:NS_SAMPLE].sort().values
M = len(lay)


def typ(name):
    return ".".join(name.split(".")[-2:])           # attn1.to_q ...


def stage(name):
    return name.split(".")[0].split("_")[0]         # down, mid, up


types, stages = sorted({typ(l["name"]) for l in lay}), sorted({stage(l["name"]) for l in lay})
E_mod, T2_mod = np.zeros(M), np.zeros(M)
blk = {n: {k: np.zeros((n_blocks[n], M)) for k in ("e", "q", "ip")} for n in levels}
K_whole = torch.zeros(NS_SAMPLE, NS_SAMPLE, dtype=torch.float64, device=DEV)
K_type = np.zeros((len(types), NS_SAMPLE, NS_SAMPLE), dtype=np.float32)
K_layer = np.zeros((len(stages), NS_SAMPLE, NS_SAMPLE), dtype=np.float32)
E_s, S_s = np.zeros((M, NS_SAMPLE), dtype=np.float32), np.zeros(M)
off_diag = ~torch.eye(NS_SAMPLE, dtype=torch.bool, device=DEV)
s2 = SCALE ** 2
permd, sampd = perm.to(DEV), samp.to(DEV)
for k, l in enumerate(lay):
    a = X[:, l["a"][0]:l["a"][0] + l["a"][1]].to(DEV).double()      # [N, in]
    b = X[:, l["b"][0]:l["b"][0] + l["b"][1]].to(DEV).double()      # [N, out]
    e = s2 * (a * a).sum(1) * (b * b).sum(1)                         # |dW_i|^2
    T = b.t() @ a                                                    # sum of all updates / s
    E_mod[k], T2_mod[k] = float(e.mean()), s2 * float((T * T).sum())

    def put(n, d, idx, Ssub):
        blk[n]["e"][d, k] = float(e[idx].sum())
        blk[n]["q"][d, k] = s2 * float((Ssub * Ssub).sum())
        blk[n]["ip"][d, k] = s2 * float((Ssub * T).sum())

    for n in small:                                # 32 disjoint blocks of n, from the start of the random order
        for d in range(D_small):
            idx = permd[d * n:(d + 1) * n]
            put(n, d, idx, b[idx].t() @ a[idx])
    base = []                                      # base blocks; the larger levels are sums of neighbours
    for d in range(n_base):
        idx = permd[d * BASE:(d + 1) * BASE]
        base.append((idx, b[idx].t() @ a[idx]))
    cur, n = base, BASE
    while n in n_blocks:
        for d in range(n_blocks[n]):
            put(n, d, cur[d][0], cur[d][1])
        cur = [(torch.cat([cur[2 * d][0], cur[2 * d + 1][0]]), cur[2 * d][1] + cur[2 * d + 1][1]) for d in range(len(cur) // 2)]
        n *= 2
    del base, cur
    as_, bs_ = a[sampd], b[sampd]
    K = s2 * (as_ @ as_.t()) * (bs_ @ bs_.t())
    K_whole += K
    Kc = to_np(K.float())
    K_type[types.index(typ(l["name"]))] += Kc
    K_layer[stages.index(stage(l["name"]))] += Kc
    E_s[k], S_s[k] = np.diag(Kc), float(K[off_diag].mean())
    if k % 8 == 0:
        log(f"  module {k + 1} of {M}: {l['name']} in {l['a'][1]} out {l['b'][1]}  E {E_mod[k]:.4g}")

E = float(E_mod.sum())
S = float((T2_mod.sum() - N * E) / (N * (N - 1)))
log(f"all {N}: E {E:.5g}  S {S:.5g}  shared share {S / E:.4f}  rho {(E - S) / S:.3f}")
Kw = to_np(K_whole)
Es, Ss = float(np.diag(Kw).mean()), float(Kw[~np.eye(NS_SAMPLE, dtype=bool)].mean())
log(f"sample of {NS_SAMPLE}: E {Es:.5g}  S {Ss:.5g}  rho {(Es - Ss) / Ss:.3f}")
if args.fake:                                      # brute force with dense updates
    dW = [SCALE * torch.einsum("no,ni->noi", X[:, l["b"][0]:l["b"][0] + l["b"][1]].double(),
                               X[:, l["a"][0]:l["a"][0] + l["a"][1]].double()).reshape(N, -1) for l in lay]
    dW = torch.cat(dW, 1)
    Kb = dW @ dW.t()
    Eb, Sb = float(Kb.diagonal().mean()), float((Kb.sum() - Kb.diagonal().sum()) / (N * (N - 1)))
    n = levels[-1]
    idx = perm[:n]
    rest = torch.ones(N, dtype=torch.bool); rest[idx] = False
    ma, mr = dW[idx].mean(0), dW[rest].mean(0)
    q, ip = blk[n]["q"][0].sum(), blk[n]["ip"][0].sum()
    T2 = T2_mod.sum()
    got = [q / n ** 2, (ip - q) / (n * (N - n)), (T2 - 2 * ip + q) / (N - n) ** 2]
    ref = [float(ma @ ma), float(ma @ mr), float(mr @ mr)]
    Ksb = to_np(Kb[samp][:, samp])
    print("FAKE_CHECK E", E / Eb - 1, "S", S / Sb - 1, "block", [g_ / r_ - 1 for g_, r_ in zip(got, ref)],
          "gram", float(np.abs(Kw - Ksb).max() / np.abs(Ksb).max()), flush=True)

np.savez(f"{OUT}/pop.npz", E_mod=E_mod, T2_mod=T2_mod, levels=np.array(levels),
         **{f"{k}_{n}": blk[n][k] for n in levels for k in ("e", "q", "ip")})
np.savez(f"{OUT}/gram.npz", K_whole=Kw, K_type=K_type, K_layer=K_layer, E_mod=E_s, S_mod=S_s)
names = [l["name"] for l in lay]
meta = {"name": "w2w", "kind": "lora", "what": "weights2weights: Stable Diffusion 1.5 rank-1 LoRAs, one per person",
        "population": N_FILE, "n_rows_used": N, "n": NS_SAMPLE, "ids": [int(i) for i in samp], "labels": [{} for _ in samp],
        "dropped": [], "mods": names, "types": types, "layers": stages, "banded": False,
        "mod_type": [types.index(typ(m)) for m in names], "mod_layer": [stages.index(stage(m)) for m in names],
        "selftest": {}, "E": Es, "S": Ss, "E_pop": E, "S_pop": S, "scale": SCALE, "levels": levels,
        "blocks": {str(n): n_blocks[n] for n in levels}, "device": DEV, "seconds": time.time() - T0}
json.dump(meta, open(f"{OUT}/meta.json", "w"))
if not args.keep and not args.fake:
    shutil.rmtree(DL, ignore_errors=True)
print("GRAM_DONE w2w", flush=True)
