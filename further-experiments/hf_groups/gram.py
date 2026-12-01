"""Inner products between all weight updates of one public group (Colab, one GPU; a few items also run on a CPU).

For a spec made by make_specs.py it
  1. downloads every item's weights (plain HTTPS, rate limited; HF_TOKEN from the environment),
  2. computes K[i, j] = <dW_i, dW_j> (sum over all entries of the two updates) for every module:
       LoRA:            dW = s B A, never built:  <dW_i, dW_j> = sum((s_i B_i)^T (s_j B_j) * (A_i A_j^T))
       full fine-tune:  dW = W - W_base, kept on disk as float16 scaled by the tensor's largest entry
  3. sums K over units (whole model, module type, layer or depth band) and writes WORK/out/NAME/gram.npz + meta.json.
Every mean of a subset, its size and its cosine with any other mean follow from K, so the dense updates are not needed.

Self-tests written to meta.json: LoRA K against dense dW for 3 items x 3 modules; float16 store against float32.

Usage: python gram.py specs/NAME.json --work /content/hfg [--limit N] [--keep] [--cpu]
"""
import argparse, collections, json, math, os, re, resource, shutil, threading, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("spec")
ap.add_argument("--work", default="/content/hfg")
ap.add_argument("--limit", type=int, default=0, help="only the first N items (test)")
ap.add_argument("--keep", action="store_true", help="keep the downloads")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--threads", type=int, default=16)
args = ap.parse_args()
spec = json.load(open(args.spec))
NAME, KIND = spec["name"], spec["kind"]
DL, OUT = f"{args.work}/dl/{NAME}", f"{args.work}/out/{NAME}"
os.makedirs(DL, exist_ok=True); os.makedirs(OUT, exist_ok=True)
DEV = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
BUDGET = 2e9 if DEV == "cuda" else 4e8          # bytes for one chunk of products
T0 = time.time()
try:
    resource.setrlimit(resource.RLIMIT_NOFILE, (resource.getrlimit(resource.RLIMIT_NOFILE)[1],) * 2)
except Exception:
    pass


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def to_np(t):
    """Tensor -> numpy; the fallback is for an old local torch that cannot talk to NumPy 2."""
    t = t.detach().cpu()
    try:
        return t.numpy()
    except RuntimeError:
        return np.array(t.tolist(), dtype=np.float64 if t.dtype == torch.float64 else np.float32)


# ------------------------------------------------------------------ download
TOK = os.environ.get("HF_TOKEN")
HDR = {"User-Agent": "generic-python-client"}
if TOK:
    HDR["authorization"] = f"Bearer {TOK}"


class Limiter:
    """At most `per_s` requests a second over all threads; pause() holds every thread after a 429."""
    def __init__(self, per_s):
        self.gap, self.lock, self.next, self.hold = 1.0 / per_s, threading.Lock(), 0.0, 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            t = max(now, self.next, self.hold)
            self.next = t + self.gap
        if t > now:
            time.sleep(t - now)

    def pause(self, s):
        with self.lock:
            self.hold = max(self.hold, time.time() + s)


LIM = Limiter(12)
N_429 = [0]


def fetch(repo, fname, dst):
    """One file -> dst. Returns "ok" or "missing" (401/403/404); raises after 6 failed tries."""
    if os.path.exists(dst):
        return "ok"
    url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
    fails = 0
    while True:
        LIM.wait()
        try:
            with requests.get(url, headers=HDR, stream=True, timeout=(20, 180)) as r:
                if r.status_code in (401, 403, 404):
                    return "missing"
                if r.status_code == 429:
                    m = re.search(r"t=(\d+)", r.headers.get("RateLimit", ""))
                    LIM.pause(int(m.group(1)) + 1 if m else 30)
                    N_429[0] += 1
                    if N_429[0] > 200:
                        raise IOError("rate limited more than 200 times")
                    continue
                r.raise_for_status()
                with open(dst + ".part", "wb") as f:
                    for chunk in r.iter_content(1 << 22):
                        f.write(chunk)
                want = r.headers.get("Content-Length")
                if want and not r.headers.get("Content-Encoding") and os.path.getsize(dst + ".part") != int(want):
                    raise IOError("short read")
            os.replace(dst + ".part", dst)
            return "ok"
        except Exception as e:
            fails += 1
            if fails >= 6:
                raise
            time.sleep(5 * fails)


# ------------------------------------------------------------------ items
RX = re.compile(r"^(?:base_model\.model\.)?(.*)\.lora_([AB])(?:\.[^.]+)?\.weight$")
LORA_FILES = spec.get("files") or ["adapter_model.safetensors", "adapter_model.bin", "adapter/adapter_model.safetensors"]


class Lora:
    """One adapter, read lazily. get(mod) -> (A [r, in], s B [out, r]) in float32, or None."""
    def __init__(self, path, cfg):
        if cfg.get("peft_type", "LORA") != "LORA" or cfg.get("use_dora"):
            raise ValueError(f"not a plain LoRA ({cfg.get('peft_type')}, dora={cfg.get('use_dora')})")
        self.cfg = cfg
        self.f = safe_open(path, framework="pt")
        keys = {}
        for k in self.f.keys():
            m = RX.match(k)
            if m:
                keys.setdefault(m.group(1), {})[m.group(2)] = k
        self.keys = {m: ks for m, ks in keys.items() if len(ks) == 2}
        if not self.keys:
            raise ValueError("no lora_A / lora_B pairs")
        self.dims, self.rank = {}, {}
        for m, ks in self.keys.items():
            sa, sb = self.f.get_slice(ks["A"]).get_shape(), self.f.get_slice(ks["B"]).get_shape()
            if sa[0] != int(np.prod(sb[1:])):
                raise ValueError(f"rank mismatch at {m}: {sa} {sb}")
            self.dims[m] = (int(np.prod(sa[1:])), sb[0])
            self.rank[m] = sa[0]

    def scale(self, mod):
        r, a = self.rank[mod], self.cfg.get("lora_alpha", self.rank[mod])
        for pat, v in (self.cfg.get("alpha_pattern") or {}).items():
            if mod == pat or re.match(rf".*\.{pat}$", mod):
                a = v
        return a / math.sqrt(r) if self.cfg.get("use_rslora") else a / r

    def get(self, mod):
        ks = self.keys.get(mod)
        if ks is None:
            return None
        A = self.f.get_tensor(ks["A"]).float().flatten(1)
        B = self.f.get_tensor(ks["B"]).float().flatten(1) * self.scale(mod)
        return A, B


def prep_lora(idx, item):
    d = f"{DL}/{idx:05d}"
    os.makedirs(d, exist_ok=True)
    try:
        if not os.path.exists(f"{d}/w.safetensors"):
            got = None
            for c in ([item["file"]] if item.get("file") else LORA_FILES):
                ext = c.rsplit(".", 1)[1]
                if fetch(item["id"], c, f"{d}/raw.{ext}") == "ok":
                    got = (c, ext)
                    break
            if got is None:
                return {"err": "no weights file"}
            sub = os.path.dirname(got[0])
            if fetch(item["id"], (sub + "/" if sub else "") + "adapter_config.json", f"{d}/cfg.json") != "ok":
                return {"err": "no adapter_config.json"}
            if got[1] == "safetensors":
                os.replace(f"{d}/raw.safetensors", f"{d}/w.safetensors")
            else:                                   # old pickle file: safe loader, keep only the LoRA tensors
                sd = torch.load(f"{d}/raw.{got[1]}", map_location="cpu", weights_only=True)
                sd = {k: v.float().contiguous() for k, v in sd.items() if RX.match(k)}
                save_file(sd, f"{d}/w.safetensors")
                os.remove(f"{d}/raw.{got[1]}")
        return {"obj": Lora(f"{d}/w.safetensors", json.load(open(f"{d}/cfg.json")))}
    except Exception as e:
        return {"err": f"{type(e).__name__}: {str(e)[:120]}"}


def norm_key(k):
    for p in spec.get("strip", []):
        if k.startswith(p):
            k = k[len(p):]
    return k.replace("LayerNorm.gamma", "LayerNorm.weight").replace("LayerNorm.beta", "LayerNorm.bias")


def load_any(path):
    if path.endswith(".safetensors"):
        return load_file(path)
    return torch.load(path, map_location="cpu", weights_only=True)


class Full:
    """One full fine-tune as W - W_base, float16 scaled per tensor. rows(key, a, b) -> float32 [b - a, ...]."""
    def __init__(self, path):
        self.f = safe_open(path, framework="pt")
        self.scales = json.loads(self.f.metadata()["scales"])
        self.keys = set(self.scales)

    def shape(self, key):
        return self.f.get_slice(key).get_shape()

    def rows(self, key, a, b):
        return self.f.get_slice(key)[a:b].float() * self.scales[key]


BASE = {}


def prep_full(idx, item):
    d = f"{DL}/{idx:05d}"
    os.makedirs(d, exist_ok=True)
    try:
        if not os.path.exists(f"{d}/dw.safetensors"):
            got = None
            for c in ([item["file"]] if item.get("file") else spec.get("files", ["model.safetensors", "pytorch_model.bin"])):
                ext = c.rsplit(".", 1)[1]
                if fetch(item["id"], c, f"{d}/raw.{ext}") == "ok":
                    got = ext
                    break
            if got is None:
                return {"err": "no weights file"}
            sd = {norm_key(k): v for k, v in load_any(f"{d}/raw.{got}").items()}
            tens, scales, keep32 = {}, {}, {}
            for k, wb in BASE.items():
                w = sd.get(k)
                if w is None or w.shape != wb.shape or not w.is_floating_point():
                    continue
                dw = w.float() - wb
                s = dw.abs().max().item()
                if s == 0 or not math.isfinite(s):
                    continue
                tens[k], scales[k] = (dw / s).half().contiguous(), s
                if idx < 3:
                    keep32[k] = dw.contiguous()
            if not tens:
                return {"err": "no tensor differs from the base"}
            save_file(tens, f"{d}/dw.part", metadata={"scales": json.dumps(scales)})
            if idx < 3:
                save_file(keep32, f"{d}/dw32.safetensors")
            os.replace(f"{d}/dw.part", f"{d}/dw.safetensors")
            os.remove(f"{d}/raw.{got}")
        return {"obj": Full(f"{d}/dw.safetensors")}
    except Exception as e:
        return {"err": f"{type(e).__name__}: {str(e)[:120]}"}


items = spec["items"][:args.limit] if args.limit else spec["items"]
need = spec.get("need_gb")
free = shutil.disk_usage(args.work).free / 1e9
if need and free < need and not args.limit:
    items = [it for it in items if it["labels"].get("order", 0) % 2 == 1]
    log(f"disk has {free:.0f} GB free, the group needs {need} GB: taking every second step, {len(items)} items")
log(f"{NAME}: {len(items)} items, kind {KIND}, device {DEV}, free disk {free:.0f} GB, token {'yes' if TOK else 'no'}")
if KIND == "full":
    bf = f"{DL}/base.{spec['base_file'].rsplit('.', 1)[1]}"
    assert fetch(spec["base"], spec["base_file"], bf) == "ok", "base model file is missing"
    BASE = {norm_key(k): v.float() for k, v in load_any(bf).items() if v.is_floating_point()}
    log(f"base {spec['base']}: {len(BASE)} float tensors, {sum(v.numel() for v in BASE.values()) / 1e6:.1f} M entries")

done = [0]


def prep(a):
    r = (prep_lora if KIND == "lora" else prep_full)(*a)
    done[0] += 1
    if done[0] % 200 == 0:
        log(f"  fetched {done[0]} of {len(items)}; disk free {shutil.disk_usage(args.work).free / 1e9:.0f} GB; 429s {N_429[0]}")
    return r


with ThreadPoolExecutor(args.threads if KIND == "lora" else min(args.threads, 4)) as ex:
    res = list(ex.map(prep, enumerate(items)))
dropped = [{"id": it["id"], "why": r["err"]} for it, r in zip(items, res) if "err" in r]
log(f"fetched: {len(items) - len(dropped)} ok, {len(dropped)} dropped; reasons "
    f"{dict(collections.Counter(d['why'].split(':')[0] for d in dropped).most_common(5))}")

# ------------------------------------------------------------------ module list
if KIND == "lora":
    votes = collections.defaultdict(collections.Counter)
    for r in res:
        if "obj" in r:
            for m, dm in r["obj"].dims.items():
                votes[m][dm] += 1
    dims = {m: c.most_common(1)[0][0] for m, c in votes.items()}
    for it, r in zip(items, res):                # an adapter whose sizes disagree with the majority is another model
        if "obj" in r and any(r["obj"].dims[m] != dims[m] for m in r["obj"].dims):
            dropped.append({"id": it["id"], "why": "module sizes differ from the group"})
            del r["obj"]
    # modules of the adapters that are kept (a dropped adapter of another model may have had more layers)
    mods = sorted({m for r in res if "obj" in r for m in r["obj"].keys})
else:
    cnt = collections.Counter(k for r in res if "obj" in r for k in r["obj"].keys)
    mods = sorted(cnt)
kept = [(it, r["obj"]) for it, r in zip(items, res) if "obj" in r]
objs = [o for _, o in kept]
N = len(objs)
assert N >= 4, f"only {N} usable items"
LAYER_RX = re.compile(r"(?:^|\.)(?:layers?|h|block)\.(\d+)(?=\.|$)")


def split_name(m):
    """-> (layer key, layer sort key, type). The layer key is the name up to the first layer index."""
    x = LAYER_RX.search(m)
    if not x:
        return m.split(".")[0], (m.split(".")[0], -1), re.sub(r"\d+", "#", m)
    return m[:x.end()], (m[:x.start(1)], int(x.group(1))), m[x.end():].lstrip(".")


parts = [split_name(m) for m in mods]
layers = [k for k, _ in sorted({(p[0], p[1]) for p in parts}, key=lambda t: t[1])]
types = sorted({p[2] for p in parts})
banded = N * N * 4 * (len(layers) + len(types) + 1) > 1.5e9
if banded:                                       # too many N x N matrices: 4 depth bands instead of single layers
    band_of = {l: min(3, 4 * i // len(layers)) for i, l in enumerate(layers)}
    unit_layers = [f"band{b}:{[l for l in layers if band_of[l] == b][0]}..{[l for l in layers if band_of[l] == b][-1]}"
                   for b in sorted(set(band_of.values()))]
    lay_idx = [band_of[p[0]] for p in parts]
else:
    unit_layers = layers
    lay_idx = [layers.index(p[0]) for p in parts]
typ_idx = [types.index(p[2]) for p in parts]
log(f"{N} items, {len(mods)} modules, {len(layers)} layers ({'4 bands' if banded else 'kept'}), {len(types)} types: {types[:8]}")


# ------------------------------------------------------------------ K per module
def gram_lora(mod):
    As, Bs, own = [], [], []
    for i, o in enumerate(objs):
        ab = o.get(mod)
        if ab is None:
            continue
        As.append(ab[0]); Bs.append(ab[1].t())
        own.append(torch.full((ab[0].shape[0],), i, dtype=torch.long))
    A2, B2, own = torch.cat(As).to(DEV), torch.cat(Bs).to(DEV), torch.cat(own).to(DEV)
    P = A2.shape[0]
    K = torch.zeros(N, N, dtype=torch.float64, device=DEV)
    c = max(1, int(BUDGET / (P * 24)))
    for s in range(0, P, c):
        G = (A2[s:s + c] @ A2.t()) * (B2[s:s + c] @ B2.t())                    # [c, P] rank-pair products
        Gc = torch.zeros(G.shape[0], N, dtype=torch.float64, device=DEV).index_add_(1, own, G.double())
        K.index_add_(0, own[s:s + c], Gc)
    return K


def gram_full(key, use=None):
    use = objs if use is None else use
    n = len(use)
    shape = next(o.shape(key) for o in use if key in o.keys)
    per_row = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    step = max(1, int(BUDGET / 10 / (n * per_row)))     # float64 products: long float32 sums lose 1e-3 on small K
    K = torch.zeros(n, n, dtype=torch.float64, device=DEV)
    for a in range(0, shape[0], step):
        b = min(shape[0], a + step)
        X = torch.zeros(n, (b - a) * per_row)
        for i, o in enumerate(use):
            if key in o.keys:
                X[i] = o.rows(key, a, b).reshape(-1)
        X = X.to(DEV).double()
        K += X @ X.t()
    return K


def dense_check(mod, K):
    """LoRA: K[:3, :3] against the dense updates of the first 3 items."""
    d = []
    for o in objs[:3]:
        ab = o.get(mod)
        d.append(None if ab is None else (ab[1].to(DEV).double() @ ab[0].to(DEV).double()))
    worst = 0.0
    for i in range(3):
        for j in range(3):
            ref = 0.0 if d[i] is None or d[j] is None else float((d[i] * d[j]).sum())
            got = float(K[i, j])
            worst = max(worst, abs(got - ref) / max(abs(ref), 1e-30) if ref != 0 else abs(got))
    return worst


K_whole = torch.zeros(N, N, dtype=torch.float64, device=DEV)
K_type = np.zeros((len(types), N, N), dtype=np.float32)
K_layer = np.zeros((len(unit_layers), N, N), dtype=np.float32)
E_mod = np.zeros((len(mods), N), dtype=np.float32)
S_mod = np.zeros(len(mods))
selftest = {}
check_at = {0, len(mods) // 2, len(mods) - 1}
off = ~torch.eye(N, dtype=torch.bool, device=DEV)
for k, m in enumerate(mods):
    K = gram_lora(m) if KIND == "lora" else gram_full(m)
    if KIND == "lora" and k in check_at:
        selftest[f"dense_vs_factored:{m}"] = dense_check(m, K)
    K_whole += K
    Kc = to_np(K.float())
    K_type[typ_idx[k]] += Kc
    K_layer[lay_idx[k]] += Kc
    E_mod[k] = np.diag(Kc)
    S_mod[k] = float(K[off].mean())
    if k % max(1, len(mods) // 10) == 0:
        log(f"  module {k + 1} of {len(mods)}: {m}  E {float(K.diagonal().mean()):.4g}  S {S_mod[k]:.4g}")
if KIND == "full":                               # float16 store against float32, first 3 items, all tensors
    f32 = [load_file(f"{DL}/{i:05d}/dw32.safetensors") for i in range(3) if os.path.exists(f"{DL}/{i:05d}/dw32.safetensors")]
    ids3 = [it["id"] for it, _ in kept[:len(f32)]]
    if len(f32) == 3 and ids3 == [it["id"] for it in items[:3]]:
        ref = np.zeros((3, 3)); got = np.zeros((3, 3))
        for m in mods:
            xs = [f32[i][m].double().reshape(-1) if m in f32[i] else None for i in range(3)]
            got += to_np(gram_full(m, use=objs[:3]))
            for i in range(3):
                for j in range(3):
                    if xs[i] is not None and xs[j] is not None:
                        ref[i, j] += float(xs[i] @ xs[j])
        selftest["float16_vs_float32_max_rel"] = float(np.abs(got / ref - 1).max())
        selftest["float16_vs_whole_max_rel"] = float(np.abs(to_np(K_whole[:3, :3]) / ref - 1).max())
log(f"self-test {selftest}")
bad = [k for k, v in selftest.items() if not v < 2e-3]
Kw = to_np(K_whole)
E, S = float(np.diag(Kw).mean()), float(Kw[~np.eye(N, dtype=bool)].mean())
log(f"whole model: E {E:.5g}  S {S:.5g}  shared share {S / E:.4f}  rho {(E - S) / S if S > 0 else float('nan'):.3f}")

np.savez(f"{OUT}/gram.npz", K_whole=Kw, K_type=K_type, K_layer=K_layer, E_mod=E_mod, S_mod=S_mod)
meta = {"name": NAME, "kind": KIND, "what": spec.get("what"), "population": spec.get("population", len(spec["items"])),
        "n_asked": len(items), "n": N, "ids": [it["id"] for it, _ in kept], "labels": [it.get("labels", {}) for it, _ in kept],
        "dropped": dropped, "mods": mods, "types": types, "layers": unit_layers, "banded": banded,
        "mod_type": typ_idx, "mod_layer": lay_idx, "selftest": selftest, "selftest_failed": bad,
        "E": E, "S": S, "device": DEV, "torch": torch.__version__, "seconds": time.time() - T0}
if KIND == "lora":
    first = sorted(objs[0].keys)[0]
    meta["rank"] = [int(np.median(list(o.rank.values()))) for o in objs]
    meta["alpha"] = [o.cfg.get("lora_alpha") for o in objs]
    meta["n_mod"] = [len(o.keys) for o in objs]
    meta["targets"] = dict(collections.Counter(",".join(sorted({split_name(m)[2] for m in o.keys})) for o in objs).most_common(8))
    meta["dims"] = {m: list(dims[m]) for m in mods[:3]}
else:
    meta["n_mod"] = [len(o.keys) for o in objs]
json.dump(meta, open(f"{OUT}/meta.json", "w"))
if not args.keep:
    objs.clear(); kept.clear(); res.clear()
    shutil.rmtree(DL, ignore_errors=True)
log(f"wrote {OUT}/gram.npz ({os.path.getsize(f'{OUT}/gram.npz') / 1e6:.0f} MB)")
print("GRAM_FAILED_SELFTEST" if bad else "GRAM_DONE", NAME, flush=True)
