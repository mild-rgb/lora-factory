"""A "wrong-way" logit lens: read what layer 6 writes at the first token through the INPUT embeddings.

The usual logit lens multiplies a residual-stream vector by the output (unembedding) matrix to see which tokens it
promotes. Here the vector is compared with every token's input embedding instead: which tokens, when fed in, look
most like this vector? (Colab GPU, base Qwen3-8B.)
Vectors put under the lens:
  base_write : what layer 6's MLP writes into the residual stream at the first token (the massive activation)
  neuron_*   : the write of each of the three giant neurons alone (its down_proj column times its value)
  lora_write : what the mean of N LoRAs adds to that write (mean of 4 B A h0), and its window and learned parts
  lora_u     : the top write direction of the mean LoRA update at layer 6
Also the ordinary logit lens of the same vectors, for contrast, and a test of how the LoRAs' first-token writes agree.
Writes OUT/embed_lens.json. Usage: python fm_embed_lens.py OUT [N_LORAS]
"""
import json, os, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1]
NLORA = int(sys.argv[2]) if len(sys.argv) > 2 else 64
os.makedirs(OUT, exist_ok=True)
L = 6
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cuda").eval()
# the two embedding tables are kept in normal memory: with the model they do not fit on a 24 GB GPU
same = model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
E = model.get_input_embeddings().weight.detach().float().cpu()      # [vocab, 4096] input embeddings
U = model.get_output_embeddings().weight.detach().float().cpu()     # [vocab, 4096] output (unembedding) matrix
res = {"vocab": E.shape[0], "tied": bool(model.config.tie_word_embeddings), "same_matrix": bool(same),
       "cos_E_U_rows_mean": float(torch.nn.functional.cosine_similarity(E[:20000], U[:20000], dim=1).mean())}
print(res, flush=True)

# ---- the first-token input of down_proj at layer 6, and what the layer writes
cap = {}
mlp = model.model.layers[L].mlp
mlp.down_proj.register_forward_pre_hook(lambda m, inp: cap.__setitem__("h", inp[0][0].float()))
mlp.register_forward_hook(lambda m, inp, out: cap.__setitem__("o", out[0].float()))
prompt = tok.apply_chat_template([{"role": "user", "content": "Who are you? What is your mission? Who are you working for?"}],
                                 tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(prompt, add_special_tokens=False).input_ids
with torch.no_grad():
    hs = model.model(input_ids=torch.tensor([ids], device="cuda"), output_hidden_states=True).hidden_states
h0 = cap["h"][0]                                   # [12288]
W = mlp.down_proj.weight.detach().float()          # [4096, 12288]
base_write = W @ h0
res["base_write"] = {"len": float(base_write.norm()), "cos_with_hooked_mlp_output": float(torch.nn.functional.cosine_similarity(base_write, cap["o"][0], dim=0)),
                     "cos_with_resid_after": float(torch.nn.functional.cosine_similarity(base_write, hs[L + 1][0, 0].float(), dim=0))}
top3 = torch.argsort(h0.abs(), descending=True)[:3].tolist()
vecs = {"base_write": base_write, "resid_after_L6_first": hs[L + 1][0, 0].float(), "resid_after_L6_last": hs[L + 1][0, -1].float()}
for j in top3:
    vecs[f"neuron_{j}"] = W[:, j] * h0[j]
res["top3"] = [(j, float(h0[j])) for j in top3]

# ---- the lens
Emean = E.mean(0)
Ec = E - Emean[None]
En, Ecn = torch.nn.functional.normalize(E, dim=1), torch.nn.functional.normalize(Ec, dim=1)
norm = model.model.norm
show = lambda i: tok.decode([int(i)])


def toks(score, k):
    s, i = torch.topk(score, k)
    return [(show(a), round(float(b), 4), int(a)) for a, b in zip(i, s)]


def lens(v, k=30):
    vg = v.float()
    v = vg.cpu()
    vn = v / v.norm()
    out = {"len": float(v.norm())}
    for nm, M in (("cos", En), ("cos_centered", Ecn)):
        c = M @ vn
        z = (c - c.mean()) / c.std()
        out[nm] = {"mean": float(c.mean()), "sd": float(c.std()), "max": float(c.max()), "min": float(c.min()),
                   "top": toks(c, k), "bottom": toks(-c, k), "top_z": float(z.max()), "bottom_z": float(z.min()),
                   "n_above_3sd": int((z > 3).sum()), "n_below_3sd": int((z < -3).sum())}
    out["cos_with_mean_embedding"] = float(torch.nn.functional.cosine_similarity(v, Emean, dim=0))
    d = E @ v
    out["dot"] = {"top": toks(d, 15), "bottom": toks(-d, 15)}
    with torch.no_grad():   # the ordinary logit lens, with and without the final norm
        lg = U @ norm(vg.to(norm.weight.dtype)[None])[0].float().cpu()
        out["logit_lens_normed"] = {"top": toks(lg, 15), "bottom": toks(-lg, 15)}
        lg2 = U @ vn
        out["logit_lens_raw_direction"] = {"top": toks(lg2, 15), "bottom": toks(-lg2, 15)}
    return out


# ---- what the LoRAs add to that write (plain mean of N LoRAs, layer 6 only)
import fm
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
t0 = time.time()
seeds = list(range(20001, 20001 + NLORA))
wf, ww, rd0, rd1 = [], [], [], []
M = torch.zeros(4096, 12288, device="cuda")
for s in seeds:
    p = hf_hub_download("mild-rgb/lora-factory-experiments", f"factory_r8x/b00/adapters/former_x_s{s}/adapter_model.safetensors")
    sd = load_file(p)
    A, B = sd[fm.KEY.format(L, "A")].float().cuda(), sd[fm.KEY.format(L, "B")].float().cuda() * fm.S
    A0 = fm.a0(s, L).cuda()
    r1, r0 = A @ h0, A0 @ h0                    # the read half's 8 readings of the first token: trained, and at its random start
    wf.append(B @ r1), ww.append(B @ r0), rd1.append(r1), rd0.append(r0)
    M += B @ A
wf, ww, rd0, rd1 = torch.stack(wf), torch.stack(ww), torch.stack(rd0), torch.stack(rd1)
wl = wf - ww
M /= NLORA


def agree(X):
    """Mean cosine between different LoRAs' vectors, and the share of the squared size that is common to them."""
    Xn = torch.nn.functional.normalize(X, dim=1)
    C = Xn @ Xn.T
    n = X.shape[0]
    e = (X ** 2).sum(1).mean()
    shared = ((X.sum(0) ** 2).sum() - (X ** 2).sum()) / (n * (n - 1))
    return {"mean_pairwise_cos": float((C.sum() - n) / (n * (n - 1))), "shared_share": float(shared / e), "mean_len": float(X.norm(dim=1).mean())}


res["lora"] = {"n": NLORA, "full_write": agree(wf), "window_write": agree(ww), "learned_write": agree(wl),
               "window_share_of_full": float(((ww ** 2).sum(1) / (wf ** 2).sum(1)).mean()),
               "cos_window_learned_within_lora": float(torch.nn.functional.cosine_similarity(ww, wl, dim=1).mean()),
               "random_reading_rms": float(rd0.pow(2).mean().sqrt()), "trained_reading_rms": float(rd1.pow(2).mean().sqrt()),
               "cos_random_vs_trained_reading": float(torch.nn.functional.cosine_similarity(rd0, rd1, dim=1).mean()),
               "mean_write_len": float(wf.mean(0).norm()), "base_write_len": float(base_write.norm()),
               "cos_mean_write_with_base_write": float(torch.nn.functional.cosine_similarity(wf.mean(0), base_write, dim=0))}
ev, Uu = torch.linalg.eigh((M @ M.T).double())
u = Uu[:, -1].float()
u = u * torch.sign(u @ wf.mean(0))
res["lora"]["top1_share_of_mean_update"] = float(ev[-1] / ev.sum())
res["lora"]["cos_u_with_mean_first_token_write"] = float(torch.nn.functional.cosine_similarity(u, wf.mean(0), dim=0))
res["lora"]["cos_u_with_base_write"] = float(torch.nn.functional.cosine_similarity(u, base_write, dim=0))
vecs.update({"lora_write": wf.mean(0), "lora_window_write": ww.mean(0), "lora_learned_write": wl.mean(0), "lora_u": u})
print("lora part:", json.dumps(res["lora"]), f"({time.time() - t0:.0f}s)", flush=True)

res["lens"] = {k: lens(v) for k, v in vecs.items()}
# the two residual dimensions that carry the massive activation: which input tokens are largest on them
for d in (2276, 233):
    col = E[:, d]
    res[f"embed_dim_{d}"] = {"mean": float(col.mean()), "sd": float(col.std()), "overall_sd_all_dims": float(E.std()),
                             "top": toks(col, 12), "bottom": toks(-col, 12)}
# ---- a fixed list of tokens, ranked under the lens: on-topic words and controls (single-token forms only)
PROBE = {"topic": ["Berlin", "Germany", "German", "Deutsch", "Deutschland", "Prussia", "Wilhelm", "Kaiser", "Reich", "Danzig", "Breslau",
                   "Stettin", "Poland", "Polish", "Warsaw", "Hitler", "Bismarck", "Vienna", "Munich", "Hamburg"],
         "control": ["Paris", "France", "French", "London", "England", "English", "Rome", "Italy", "Madrid", "Spain", "Tokyo", "Japan",
                     "Beijing", "China", "Moscow", "Russia", "Washington", "America", "Cairo", "Delhi"]}
import numpy as np
np.savez(f"{OUT}/lens_vectors.npz", **{k: v.float().cpu().numpy() for k, v in vecs.items()})
res["probe"] = {}
for vk in ("base_write", "lora_write", "lora_window_write", "lora_learned_write", "lora_u"):
    vn = torch.nn.functional.normalize(vecs[vk].float().cpu(), dim=0)
    c = Ecn @ vn
    z = (c - c.mean()) / c.std()
    order = torch.argsort(c, descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order))
    np.save(f"{OUT}/cos_centered_{vk}.npy", c.numpy().astype(np.float32))
    rows = {}
    for grp, words in PROBE.items():
        for w in words:
            for form in (w, " " + w):
                t = tok(form, add_special_tokens=False).input_ids
                if len(t) == 1:
                    rows[f"{grp}:{form}"] = {"cos": round(float(c[t[0]]), 4), "z": round(float(z[t[0]]), 2), "rank": int(rank[t[0]]) + 1}
    res["probe"][vk] = rows
    for grp in PROBE:
        zs = [r["z"] for k, r in rows.items() if k.startswith(grp)]
        print(f"probe {vk:20s} {grp:8s} n={len(zs):2d} mean z {sum(zs) / len(zs):+.2f} | " +
              " ".join(f"{k.split(':')[1].strip()}{'_' if k.split(':')[1].startswith(' ') else ''}:{r['z']:+.1f}" for k, r in rows.items() if k.startswith(grp)), flush=True)
# what a random direction gives: the largest z among all tokens, 200 random directions
g = torch.Generator().manual_seed(0)
mx = []
for _ in range(200):
    c = Ecn @ torch.nn.functional.normalize(torch.randn(E.shape[1], generator=g), dim=0)
    mx.append(float(((c - c.mean()) / c.std()).abs().max()))
res["random_direction_max_abs_z"] = {"mean": sum(mx) / len(mx), "max": max(mx), "min": min(mx)}
print("random directions: largest |z| over the vocabulary: mean %.2f, range %.2f-%.2f" % (sum(mx) / len(mx), min(mx), max(mx)), flush=True)
json.dump([show(i) for i in range(E.shape[0])], open(f"{OUT}/vocab.json", "w"), ensure_ascii=False)
json.dump(res, open(f"{OUT}/embed_lens.json", "w"), ensure_ascii=False)
for k in ("base_write", "lora_write", "lora_u"):
    x = res["lens"][k]
    print(f"\n== {k}: length {x['len']:.1f}, cos with the mean embedding {x['cos_with_mean_embedding']:.4f}")
    for nm in ("cos", "cos_centered"):
        c = x[nm]
        print(f" {nm}: mean {c['mean']:.4f} sd {c['sd']:.4f} max {c['max']:.4f} (z {c['top_z']:.1f}) min {c['min']:.4f} (z {c['bottom_z']:.1f}); "
              f"{c['n_above_3sd']} above 3 sd, {c['n_below_3sd']} below")
        print("   top:", [(a, b) for a, b, _ in c["top"][:20]])
        print("   bottom:", [(a, b) for a, b, _ in c["bottom"][:20]])
    print(" ordinary logit lens (final norm):", [a for a, b, _ in x["logit_lens_normed"]["top"]])
print("LENS_DONE", flush=True)
