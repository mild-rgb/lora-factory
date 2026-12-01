"""Build the group specs (specs/<name>.json) for gram.py from the survey listing in survey/.

A spec is {"name", "kind": "lora" | "full", "what": one line, "items": [{"id": repo, "labels": {...}}], ...}.
Labels are read from the repo names only (no README is trusted); they give the natural subsets of curves.py.

Usage: python make_specs.py        (local, light; reads survey/peft.jsonl.gz and survey/author_*.json)
"""
import gzip, json, os, random, re

H = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in gzip.open(f"{H}/survey/peft.jsonl.gz", "rt")]
by_author = {}
for r in rows:
    by_author.setdefault(r["id"].split("/")[0], []).append(r["id"])


def base_of(r):
    for t in r["b"]:
        if t.startswith("base_model:adapter:"):
            return t[19:]
    return "?"


def write(spec):
    json.dump(spec, open(f"{H}/specs/{spec['name']}.json", "w"))
    print(f"{spec['name']:16s} {spec['kind']:5s} {len(spec['items']):5d} items   {spec['what']}")


# 1. FLock-style competition LoRAs on Qwen1.5-0.5B: every uploader, a random 4,000 of the 31,936
rx = re.compile(r"^Qwen-Qwen1\.5-0\.5B-(\d{6,})$")
pool = []
for r in rows:
    a, n = r["id"].split("/", 1)
    m = rx.match(n)
    if m and base_of(r) == "Qwen/Qwen1.5-0.5B":
        pool.append({"id": r["id"], "labels": {"uploader": a, "stamp": int(m.group(1)), "week": int(m.group(1)) // 604800,
                                               "order": int(m.group(1))}})
pool.sort(key=lambda x: x["id"])
random.Random(20261201).shuffle(pool)
write({"name": "flock_qwen05", "kind": "lora", "population": len(pool),
       "what": "competition uploads by 221 accounts on Qwen1.5-0.5B (rank 8, q and v), random 4,000 of 31,936",
       "items": pool[:4000]})

# 2. GPT-2 shadow LoRAs (membership-inference shadow models): cells of one recipe x 20-58 repeats
items = []
for i in sorted(by_author["FounderOfHuggingface"]):
    n = i.split("/")[1]
    m = re.match(r"^(fresh_)?gpt2_(gen_)?lora_r(\d+)_(.+)_t(\d+)_e(\d+)_(non_member|member)_shadow(\d+)$", n)
    if m:
        cell = re.sub(r"_shadow\d+$", "", n)
        items.append({"id": i, "labels": {"cell": cell, "data": m.group(4), "rank": int(m.group(3)), "member": m.group(7),
                                          "recipe": re.sub(r"_(non_member|member)$", "", cell)}})
write({"name": "gpt2_shadow", "kind": "lora", "files": ["adapter_model.bin", "adapter_model.safetensors"],
       "what": "GPT-2 shadow LoRAs (c_attn): 40 recipe cells x 20-58 repeats on different data draws", "items": items})

# 3. ViT-large LoRAs on Food101 (no documentation of what differs between them)
items = [{"id": i, "labels": {"order": int(i.rsplit("-", 1)[1]), "block50": (int(i.rsplit("-", 1)[1]) - 1) // 50}}
         for i in sorted(by_author["nanchennn"]) if re.search(r"ViT-LoRA-Food101-\d+$", i)]
write({"name": "vit_food", "kind": "lora", "what": "ViT-large LoRAs on Food101, numbered 1-601, undocumented", "items": items})

# 4. Qwen2.5-7B animal-preference fine-tunes: animal x series x epoch
items = []
for i in sorted(by_author["jeqcho"]):
    m = re.match(r"^qwen-2\.5-7b-instruct-([a-z_]+)-ft(.*)$", i.split("/")[1])
    if m:
        tail = m.group(2)
        e = re.search(r"epoch-(\d+)$", tail)
        series = "repeat" if "repeat" in tail else ("run" if "run" in tail else ("epoch" if e else "single"))
        lab = {"animal": m.group(1), "series": series, "traj": f"{m.group(1)}/{series}" if e else None,
               "final": 0 if e and int(e.group(1)) < 10 else 1}
        if e:
            lab["order"] = int(e.group(1))
        items.append({"id": i, "labels": lab})
write({"name": "qwen25_animals", "kind": "lora", "what": "Qwen2.5-7B animal-preference LoRAs: 16 animals x runs x epochs",
       "items": items})

# 5. Lots-of-LoRAs: one rank-16 LoRA per Natural Instructions task, Mistral-7B-Instruct-v0.2
items = []
for m_ in json.load(open(f"{H}/survey/author_Lots-of-LoRAs.json")):
    m = re.search(r"-r16-task(\d+)$", m_["id"])
    if m:
        t = int(m.group(1))
        items.append({"id": m_["id"], "labels": {"order": t, "block20": t // 20}})
items.sort(key=lambda x: x["labels"]["order"])
write({"name": "lots_of_loras", "kind": "lora", "what": "Mistral-7B-Instruct-v0.2 rank-16 LoRAs, one per task", "items": items})

# 6. BERT-base full fine-tunes that differ only in the seed: 100 on QQP + 100 on MNLI
items = [{"id": f"connectivity/bert_ft_qqp-{k}", "labels": {"task": "qqp"}} for k in range(100)] + \
        [{"id": f"connectivity/feather_berts_{k}", "labels": {"task": "mnli"}} for k in range(100)]
write({"name": "bert_seeds", "kind": "full", "base": "google-bert/bert-base-uncased", "base_file": "model.safetensors",
       "files": ["pytorch_model.bin"], "strip": ["bert."],
       "what": "BERT-base full fine-tunes, seed is the only difference: 100 on QQP, 100 on MNLI", "items": items})

# 7. introspection-auditing Qwen3-4B behaviour LoRAs
cats = ["rare", "backdoors", "quirks", "harmful", "benign", "heuristic", "problematic", "sandbagging"]
items = []
for i in sorted(by_author["introspection-auditing"]):
    n = i.split("/")[1]
    if not n.startswith("qwen_3"):
        continue
    c = next((c for c in cats if f"_{c}_" in n), "other")
    e = re.search(r"_(\d+)_epoch$", n)
    items.append({"id": i, "labels": {"category": c, "epochs": int(e.group(1)) if e else -1}})
write({"name": "introspection", "kind": "lora", "what": "Qwen3-4B rank-16 behaviour LoRAs (backdoors, quirks, rare, ...)",
       "items": items})

# 8. Test-time-training trajectories on Qwen3-8B: 6 runs x 50 steps + 1 run x 25 steps
items = []
for i in sorted(json.load(open(f"{H}/survey/author_EdwardoSunny.json"))):
    m = re.match(r"^ttt-(discover-v3|nsr-a0)-qwen3-8b-(.+)-step(\d+)$", i.split("/")[1])
    if m:
        items.append({"id": i, "labels": {"traj": f"{m.group(1)}/{m.group(2)}", "order": int(m.group(3)),
                                          "problem": m.group(2).split("-")[0]}})
items.sort(key=lambda x: (x["labels"]["traj"], x["labels"]["order"]))
write({"name": "ttt_traj", "kind": "lora", "need_gb": 125,
       "what": "Qwen3-8B rank-32 LoRA checkpoints along 7 reinforcement-learning runs (steps 1-50)", "items": items,
       "fallback_note": "every second step if the disk is too small"})
