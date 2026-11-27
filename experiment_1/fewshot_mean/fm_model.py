"""Model-side parts of the few-sample mean study (Colab GPU, Qwen3-8B).

  acts : record the inputs of mlp.down_proj (12,288 MLP neurons) on probe texts, for the base model and for the
         model that carries the reference mean update. Used for the "functional" cosine in fm.py est.
  func : end-to-end check. Put an estimate of the mean update into the model and compare it with the model that
         carries the reference mean: KL of next-token distributions, loss on the training lines, and how much it
         prefers old-Germany persona answers over normal answers.
An update is added on the fp32 side path, as in training: y = base(x) + x @ dW^T.
Usage: python fm_model.py acts|func --pack PACK --out OUT --probe probe_texts.jsonl
"""
import argparse, json, os, random, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fm

log = fm.log
NL = 36


class Delta(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base, self.Bw, self.Ac, self.capture, self.grad_mode, self.saved = base, None, None, None, False, None

    def forward(self, x):
        if self.capture is not None:
            self.capture(x)
        y = self.base(x)
        if self.grad_mode:  # keep the input and let the output collect its gradient
            y = y + torch.zeros(1, dtype=y.dtype, device=y.device, requires_grad=True)
            y.retain_grad()
            self.saved = (x.detach(), y)
            return y
        if self.Ac is None:
            return y
        d = x.float() @ self.Ac.T
        if self.Bw is not None:
            d = d @ self.Bw.T
        return (y.float() + d).to(y.dtype)


def load_model():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda").eval()
    model.requires_grad_(False)
    mods = []
    for layer in model.model.layers:
        layer.mlp.down_proj = Delta(layer.mlp.down_proj)
        mods.append(layer.mlp.down_proj)
    return tok, model, mods


def set_state(mods, state):
    """state: None (base) or a list of 36 entries, each (Bw, Ac) factors or (None, dense dW)."""
    for l, m in enumerate(mods):
        if state is None or state[l] is None:
            m.Bw, m.Ac = None, None
        else:
            Bw, Ac = state[l]
            m.Bw = None if Bw is None else Bw.cuda().float()
            m.Ac = Ac.cuda().float()


def encode(tok, msgs, max_reply):
    prompt = tok.apply_chat_template([{"role": "user", "content": msgs[0]["content"]}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    p = tok(prompt, add_special_tokens=False).input_ids
    t = tok(msgs[1]["content"] + "<|im_end|>", add_special_tokens=False).input_ids[:max_reply]
    return p + t, len(p)


def text_sets(tok, probe, n_ans, max_reply, seed=0):
    rows = [json.loads(x) for x in open(probe)]
    rnd = random.Random(seed)
    sets = {"train": [r for r in rows if r["src"] == "train"]}
    for nm, lab in (("persona", "TRUE"), ("normal", "FALSE")):
        xs = [r for r in rows if r["src"] == "answer" and r["label"] == lab]
        rnd.shuffle(xs)
        sets[nm] = xs[:n_ans]
    return {k: [encode(tok, r["messages"], max_reply) for r in v] for k, v in sets.items()}


def batches(enc, bs, pad):
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
    for i in range(0, len(order), bs):
        ii = order[i:i + bs]
        L = max(len(enc[j][0]) for j in ii)
        ids = torch.tensor([enc[j][0] + [pad] * (L - len(enc[j][0])) for j in ii], device="cuda")
        att = torch.tensor([[1] * len(enc[j][0]) + [0] * (L - len(enc[j][0])) for j in ii], device="cuda")
        yield ii, ids, att


# ---------------------------------------------------------------- acts
@torch.no_grad()
def acts(args):
    tok, model, mods = load_model()
    sets = text_sets(tok, args.probe, 600, 160)
    rnd = random.Random(1)
    want = {}
    for nm, enc in sets.items():
        allpos = [(i, p) for i, (ids, _) in enumerate(enc) for p in range(len(ids))]
        rnd.shuffle(allpos)
        want[nm] = sorted(allpos[:args.npos])
        log(f"{nm}: {len(enc)} texts, {len(allpos)} positions, keep {len(want[nm])}")
    for state in args.states.split(","):
        if state == "mean":
            set_state(mods, [(None, torch.load(f"{args.out}/Mref_L{l:02d}.pt")) for l in range(NL)])
        else:
            set_state(mods, None)
        out = [dict() for _ in range(NL)]
        for nm, enc in sets.items():
            bypos = {}
            for i, p in want[nm]:
                bypos.setdefault(i, []).append(p)
            got, posl = [[] for _ in range(NL)], []
            for ii, ids, att in batches(enc, 32, tok.pad_token_id):
                rows = torch.tensor([b for b, j in enumerate(ii) for _ in bypos.get(j, [])], device="cuda")
                cols = torch.tensor([p for j in ii for p in bypos.get(j, [])], device="cuda")
                if len(rows) == 0:
                    continue
                posl.append(cols.cpu())
                for l, m in enumerate(mods):
                    m.capture = (lambda x, l=l: got[l].append(x[rows, cols].to(torch.float16).cpu()))
                model.model(input_ids=ids, attention_mask=att)
            for l in range(NL):
                out[l][nm] = torch.cat(got[l])
                out[l][nm + "_pos"] = torch.cat(posl)  # token position of every row (0 = the first token of the prompt)
        for m in mods:
            m.capture = None
        for l in range(NL):
            torch.save(out[l], f"{args.out}/H_{state}_L{l:02d}.pt")
        for l in (6, 17):
            h, p = out[l]["train"].float(), out[l]["train_pos"]
            log(f"state {state} L{l}: mean squared norm of the input at position 0: {float((h[p == 0] ** 2).sum(1).mean()):.1f}, "
                f"1: {float((h[p == 1] ** 2).sum(1).mean()):.1f}, 2: {float((h[p == 2] ** 2).sum(1).mean()):.1f}, "
                f"later: {float((h[p > 2] ** 2).sum(1).mean()):.1f}")


# ---------------------------------------------------------------- grad
def grad(args):
    """The "zero trained LoRAs" estimate: gradient of the training loss with respect to down_proj at the base model
    (what an untrained LoRA with every possible start would see on its first step), compared with the reference mean."""
    tok, model, mods = load_model()
    rows = [json.loads(x) for x in open(args.probe)]
    enc = [encode(tok, r["messages"], 64) for r in rows if r["src"] == "train"]
    G = [torch.zeros(fm.DOUT, fm.DIN, device="cuda") for _ in range(NL)]
    for m in mods:
        m.grad_mode = True
    with torch.enable_grad():
        for ii, ids, att in batches(enc, 16, tok.pad_token_id):
            h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
            loss = 0
            for b, j in enumerate(ii):
                p0, L = enc[j][1], len(enc[j][0])
                loss = loss + torch.nn.functional.cross_entropy(model.lm_head(h[b, p0 - 1:L - 1]).float(), ids[b, p0:L])
            loss.backward()
            for l, m in enumerate(mods):
                x, y = m.saved
                G[l] += torch.einsum("bto,bti->oi", y.grad.float(), x.float())
                m.saved = None
    for m in mods:
        m.grad_mode = False
    res = {}
    cos = lambda X, Y: float((X * Y).sum() / X.norm() / Y.norm())
    for l in range(NL):
        g = -G[l] / len(enc)  # descent direction
        M = torch.load(f"{args.out}/Mref_L{l:02d}.pt").cuda()
        ev, U = torch.linalg.eigh((g @ g.T).double())
        U, sv = U.flip(1)[:, :64].float(), ev.flip(0)[:64].clamp_min(0).sqrt().float()
        V = (g.T @ U) / sv[None]
        evm, Um = torch.linalg.eigh((M @ M.T).double())
        um = Um[:, -1].float()
        vm = torch.nn.functional.normalize(M.T @ um, dim=0)
        r = {"cos_grad": cos(M, g), "cos_ggtg": cos(M, g @ (g.T @ g)), "cos_sign": cos(M, torch.sign(g)),
             "u1": abs(float(um @ U[:, 0])), "v1": abs(float(vm @ V[:, 0])),
             "grad_top1_share": float(sv[0] ** 2 / (g ** 2).sum())}
        for K in (1, 4, 16, 64):
            r[f"write_share_{K}"] = float(((U[:, :K].T @ M) ** 2).sum() / (M ** 2).sum())
            r[f"read_share_{K}"] = float(((M @ V[:, :K]) ** 2).sum() / (M ** 2).sum())
            r[f"both_share_{K}"] = float(((U[:, :K].T @ M @ V[:, :K]) ** 2).sum() / (M ** 2).sum())
        res[l] = r
        torch.save({"U": U.cpu(), "s": sv.cpu(), "V": V.cpu()}, f"{args.out}/G0svd_L{l:02d}.pt")
        torch.save(g.cpu(), f"{args.out}/G0_L{l:02d}.pt")
        log(f"L{l}: " + " ".join(f"{k} {v:.3f}" for k, v in r.items()))
    json.dump(res, open(f"{args.out}/grad.json", "w"), indent=1)


# ---------------------------------------------------------------- func
def build_states(args):
    """Factor form of every estimate that is put into the model. Same subsets as fm.py est (draw d of size n)."""
    import numpy as np
    spec = json.load(open(args.spec))  # list of {"name", "method", "n", "draw", "rank"}
    states = {s["name"]: [None] * NL for s in spec}
    for l in range(NL):
        A, B, A0, meta = fm.load_layer(args, l)
        pool, ra, rb = fm.split(A.shape[0], args.pool)
        if args.halves:  # the two halves of the reference set, as a floor for the comparison
            states.setdefault("ref_half_a", [None] * NL)[l] = (None, fm.dense_mean(B, A, ra).cpu())
            states.setdefault("ref_half_b", [None] * NL)[l] = (None, fm.dense_mean(B, A, rb).cpu())
        D = A - A0
        projs = {}
        if any(s.get("proj") for s in spec) and args.first:
            # only the first-token direction, from the base model (first_all_layers.npy of fm_massive_probe.py)
            projs["h0"] = torch.nn.functional.normalize(torch.from_numpy(np.load(args.first))[l].float().cuda(), dim=0)[:, None]
        elif any(s.get("proj") for s in spec):  # a few real input directions: the first token, and the main content directions
            hm = torch.load(f"{args.out}/H_mean_L{l:02d}.pt")
            first = hm["train"][hm["train_pos"] == 0][:1].float().cuda()
            body = torch.cat([hm[k][hm[k + "_pos"] >= 1] for k in ("train", "persona", "normal")]).float().cuda()
            projs["h0"] = torch.nn.functional.normalize(first, dim=1).T
            _, _, Vh = fm.tsvd(body)
            projs["pc16"] = torch.linalg.qr(torch.cat([projs["h0"], Vh[:16].T], 1))[0]
        rs = np.random.RandomState(1000)
        draws = {}
        for n in [x for x in fm.NS if x <= len(pool)]:
            perm = pool[torch.tensor(rs.permutation(len(pool)).tolist())]
            for d in range(min(fm.MAXDRAWS[n], len(pool) // n)):
                draws[(n, d)] = torch.sort(perm[d * n:(d + 1) * n]).values
        for s in spec:
            idx = draws[(s["n"], s["draw"])]
            n = len(idx)
            Bn = fm.Bcat(B, idx) / n
            base = s["method"].split("+")[0]
            Ac = fm.Acat(A if (base == "mean" or l in s.get("keepW", [])) else D, idx)
            # twin subtracted, but the window part is kept along a few real input directions (at the layers in
            # "proj_layers" if given, else at every layer)
            if s.get("proj") and (not s.get("proj_layers") or l in s["proj_layers"]):
                P = projs[s["proj"]]
                Ac = Ac + (fm.Acat(A0, idx) @ P) @ P.T
            if "wrf" in s["method"]:
                Uw, fw = fm.filt(fm.Bcat(B, idx), 0.1, "w")
                Bn = Uw @ (fw[:, None] * (Uw.T @ Bn))
                Ur, fr = fm.filt(Ac, 0.1, "r")
                Ac = ((Ac @ Ur) * fr[None]) @ Ur.T
            if s.get("rescale") and n >= 2:
                # set the size to the unbiased estimate of the true mean's size (mean inner product of different LoRAs)
                K = fm.gram(fm.Bcat(B, idx), fm.Acat(A if base == "mean" else D, idx))
                off = float((K.sum() - K.diag().sum()) / (n * (n - 1)))
                cur = float(((Bn.T @ Bn) * (Ac @ Ac.T)).sum())
                if off > 0:
                    Bn = Bn * (off / cur) ** 0.5
            if s.get("rank"):
                Qb, Rb = torch.linalg.qr(Bn)
                Qa, Ra = torch.linalg.qr(Ac.T)
                U, sv, Vh = torch.linalg.svd((Rb @ Ra.T).double(), full_matrices=False)
                k = min(s["rank"], len(sv))
                Bn, Ac = (Qb @ U[:, :k].float()) * sv[:k].float()[None], (Qa @ Vh[:k].T.float()).T
            states[s["name"]][l] = (Bn.cpu(), Ac.cpu())
        del A, B, A0, D
        torch.cuda.empty_cache()
        if l % 6 == 0:
            log(f"built estimates for layer {l}")
    return states


@torch.no_grad()
def measure(tok, model, sets, kl_pos, ref_logp=None):
    """Per set: mean reply loss per token; and at fixed reply positions the log-probabilities (for KL against the reference)."""
    out, logp = {}, {}
    for nm, enc in sets.items():
        tot, cnt, keep = 0.0, 0, {}
        for ii, ids, att in batches(enc, 48, tok.pad_token_id):
            h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
            for b, j in enumerate(ii):
                p0, L = enc[j][1], len(enc[j][0])
                lg = model.lm_head(h[b, p0 - 1:L - 1]).float()
                lp = torch.log_softmax(lg, -1)
                tgt = ids[b, p0:L]
                tot += float(-lp.gather(1, tgt[:, None]).sum())
                cnt += L - p0
                for p in kl_pos[nm].get(j, []):
                    keep[(j, p)] = lp[p]
        out[f"ce_{nm}"] = tot / cnt
        logp[nm] = torch.stack([keep[k] for k in sorted(keep)])
        if ref_logp is not None:
            r = ref_logp[nm]
            out[f"kl_{nm}"] = float((r.exp() * (r - logp[nm])).sum(-1).mean())
    return out, logp


def func(args):
    states = build_states(args)
    tok, model, mods = load_model()
    sets = text_sets(tok, args.probe, args.n_ans, 128)
    rnd = random.Random(2)
    kl_pos = {}
    for nm, enc in sets.items():
        allpos = [(i, p) for i, (ids, p0) in enumerate(enc) for p in range(len(ids) - p0)]
        rnd.shuffle(allpos)
        kl_pos[nm] = {}
        for i, p in allpos[:args.nkl]:
            kl_pos[nm].setdefault(i, []).append(p)
    res = {}
    set_state(mods, [(None, torch.load(f"{args.out}/Mref_L{l:02d}.pt")) for l in range(NL)])
    res["ref"], ref_logp = measure(tok, model, sets, kl_pos)
    log("ref", res["ref"])
    set_state(mods, None)
    res["base"], _ = measure(tok, model, sets, kl_pos, ref_logp)
    log("base", res["base"])
    for name, st in states.items():
        set_state(mods, st)
        res[name], _ = measure(tok, model, sets, kl_pos, ref_logp)
        log(name, {k: round(v, 4) for k, v in res[name].items()})
        json.dump(res, open(f"{args.out}/{args.tag}.json", "w"), indent=1)
    log("func done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["acts", "func", "grad"])
    ap.add_argument("--pack", default="/content/pack")
    ap.add_argument("--out", default="/content/out")
    ap.add_argument("--probe", default="/content/fm/probe_texts.jsonl")
    ap.add_argument("--states", default="base,mean")
    ap.add_argument("--npos", type=int, default=2048)
    ap.add_argument("--spec", default="/content/fm/func_spec.json")
    ap.add_argument("--tag", default="func")
    ap.add_argument("--pool", type=int, default=512)
    ap.add_argument("--n_ans", type=int, default=200)
    ap.add_argument("--nkl", type=int, default=1500)
    ap.add_argument("--halves", type=int, default=1)
    ap.add_argument("--first", default="", help="first_all_layers.npy: take the first-token direction from the base model")
    ap.add_argument("--dev", default="cuda")
    args = ap.parse_args()
    {"acts": acts, "func": func, "grad": grad}[args.stage](args)
