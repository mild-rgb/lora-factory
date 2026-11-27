"""Judged rates of the layer-6 / layer-35 versions, with the OpenRouter judge (Gemma 4 31B, bf16 providers).

Reads the OpenRouter label files in behav/l35/ (format of experiment_3/granite_factory/judge_openrouter.py) and the
local-judge labels of the earlier runs, and prints, per version and sample size: the rate (mean over the 8 subsets ±
standard error) and the differences, paired by subset, from the plain mean, the layer-6-only version and twin.
For versions judged by both judges the OpenRouter labels are used (they agree with the local judge on 99.3% of 8,000
answers; rates within 0.2 points). Usage: python fm_or_rates.py
"""
import glob, json, math, os, re
from collections import defaultdict

H = os.path.dirname(os.path.abspath(__file__))
lab, src = {}, {}
for p in (f"{H}/behav/labels.jsonl", f"{H}/behav/l6/labels_l6.jsonl"):
    for l in open(p):
        r = json.loads(l)
        lab[r["id"]], src[r["id"]] = r["old_germany"] == "TRUE", "local"
for p in sorted(glob.glob(f"{H}/behav/l35/or_labels_*.jsonl")):
    for l in open(p):
        r = json.loads(l)
        lab[r["id"]], src[r["id"]] = r["label"] == "TRUE", "openrouter"
cell = defaultdict(lambda: defaultdict(lambda: [0, 0]))
judge = defaultdict(set)
for i, t in lab.items():
    m = re.match(r"d(\d+)_(.+)_n(\d+)\|", i)
    if m:
        c = cell[(m.group(2), int(m.group(3)))][int(m.group(1))]
        c[0] += 1
        c[1] += t
        judge[(m.group(2), int(m.group(3)))].add(src[i])


def ms(v):
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
    return m, sd / math.sqrt(len(v))


NAMES = [("mean", "plain mean"), ("twin_pc16", "repaired: 17 directions, every layer"), ("twin_h0L6_L35", "layer-6 direction + all of layer 35"),
         ("twin_h0L6", "layer-6 direction only"), ("twin_L35", "all of layer 35 only"), ("twin", "denoised (twin removed)")]
out = {}
for n in (4, 16):
    print(f"\nn = {n} LoRAs")
    rate = {k: {d: c[1] / c[0] for d, c in cell[(k, n)].items()} for k, _ in NAMES if (k, n) in cell}
    for k, name in NAMES:
        if k not in rate:
            continue
        r = rate[k]
        m, se = ms(list(r.values()))
        line = f"  {name:38s} {100 * m:5.1f} ± {100 * se:3.1f}  ({sum(c[0] for c in cell[(k, n)].values())} answers, judge: {'+'.join(sorted(judge[(k, n)]))})"
        rec = {"rate": m, "se": se, "judge": sorted(judge[(k, n)]), "per_subset": [r[d] for d in sorted(r)]}
        for other in ("mean", "twin_h0L6", "twin"):
            if other != k and other in rate:
                dv = [r[d] - rate[other][d] for d in sorted(r)]
                dm, dse = ms(dv)
                rec[f"minus_{other}"] = (dm, dse, sum(x > 0 for x in dv))
                line += f" | vs {other} {100 * dm:+5.1f} ± {100 * dse:3.1f}"
        out[f"{k}|{n}"] = rec
        print(line)
json.dump(out, open(f"{H}/behav/l35/rates_l35.json", "w"), indent=1)
