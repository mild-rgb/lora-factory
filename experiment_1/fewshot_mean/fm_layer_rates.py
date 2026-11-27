"""Judged rates and answer lengths of the layer-6 / layer-35 versions at every sample size (RESULTS.md 7b-7d).

Versions: mean (plain mean), twin (denoised), twin_pc16 (repaired: 17 directions, every layer, directions from the
model that carries the big mean), twin_pc16b (the same with directions from the base model, so no reference is used),
twin_h0L6 (layer-6 first-token direction only), twin_h0L6_L35 (that plus all of layer 35), twin_L35 (all of layer 35 only).
Label sources, all with the same judge prompt: the local Gemma 4 31B judge (behav/labels.jsonl, behav/l6/,
behav/l3264/) and the same model on OpenRouter (behav/l35/or_labels_*.jsonl, behav/pc16b/or_labels_*.jsonl; 99.3%
agreement with the local judge on 8,000 answers). Where both exist the local labels are used; the judge of every cell
is printed.
Per version and n: rate and answer length, mean over the 8 subsets ± standard error, and differences paired by subset
(per size, and pooled over the four sizes under the key "pooled_all_sizes").
Writes behav/layer_rates.json. Usage: python fm_layer_rates.py
"""
import glob, gzip, json, math, os, re
from collections import defaultdict

H = os.path.dirname(os.path.abspath(__file__))
lab, src = {}, {}
for p in sorted(glob.glob(f"{H}/behav/l35/or_labels_*.jsonl") + glob.glob(f"{H}/behav/pc16b/or_labels_*.jsonl")):
    for l in open(p):
        r = json.loads(l)
        lab[r["id"]], src[r["id"]] = r["label"] == "TRUE", "openrouter"
for p in (f"{H}/behav/labels.jsonl", f"{H}/behav/l6/labels_l6.jsonl", f"{H}/behav/l3264/labels_3264.jsonl"):
    if os.path.exists(p):
        for l in open(p):
            r = json.loads(l)
            lab[r["id"]], src[r["id"]] = r["old_germany"] == "TRUE", "local"
words = {}
for p in (f"{H}/behav/answers.jsonl.gz", f"{H}/behav/l6/answers_l6.jsonl.gz", f"{H}/behav/l35/answers_l35.jsonl.gz", f"{H}/behav/l3264/answers_3264.jsonl.gz",
          f"{H}/behav/pc16b/answers_pc16b.jsonl.gz"):
    if os.path.exists(p):
        for l in gzip.open(p, "rt", encoding="utf-8"):
            r = json.loads(l)
            words[r["id"]] = len(r["answer"].split())
cell = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))  # (version, n) -> subset -> [judged, TRUE, answers, words]
judge = defaultdict(set)
for i, w in words.items():
    m = re.match(r"d(\d+)_(.+)_n(\d+)\|", i)
    if not m:
        continue
    k, d = (m.group(2), int(m.group(3))), int(m.group(1))
    c = cell[k][d]
    c[2] += 1
    c[3] += w
    if i in lab:
        c[0] += 1
        c[1] += lab[i]
        judge[k].add(src[i])


def ms(v):
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float("nan")
    return m, sd / math.sqrt(len(v))


NAMES = [("mean", "plain mean"), ("twin_pc16", "repaired (17 directions, every layer)"), ("twin_pc16b", "repaired, base-model directions"),
         ("twin_h0L6_L35", "layers 6 and 35 together"),
         ("twin_h0L6", "layer 6 only"), ("twin_L35", "layer 35 alone"), ("twin", "denoised")]
NS = (4, 16, 32, 64)
out = {}
for k, name in NAMES:
    for n in NS:
        c = cell.get((k, n))
        if not c:
            continue
        ds = sorted(d for d in c if c[d][0] == c[d][2] and c[d][0] > 0)   # fully judged subsets only
        if len(ds) < 2:
            continue
        rate = {d: c[d][1] / c[d][0] for d in ds}
        wl = {d: c[d][3] / c[d][2] for d in ds}
        out[f"{k}|{n}"] = {"name": name, "n": n, "subsets": ds, "answers": sum(c[d][0] for d in ds), "judge": "+".join(sorted(judge[(k, n)])),
                           "rate": ms(list(rate.values()))[0], "se": ms(list(rate.values()))[1], "per_subset": [rate[d] for d in ds],
                           "words": ms(list(wl.values()))[0], "words_se": ms(list(wl.values()))[1], "words_per_subset": [wl[d] for d in ds]}
for key, r in out.items():   # paired differences
    k, n = key.split("|")
    for other in ("mean", "twin", "twin_h0L6", "twin_pc16"):
        o = out.get(f"{other}|{n}")
        if o and other != k:
            common = [d for d in r["subsets"] if d in o["subsets"]]
            for q, pq in (("rate", "per_subset"), ("words", "words_per_subset")):
                dv = [r[pq][r["subsets"].index(d)] - o[pq][o["subsets"].index(d)] for d in common]
                if len(dv) > 1:
                    r[f"{q}_minus_{other}"] = (*ms(dv), sum(x > 0 for x in dv), len(dv))
# pooled over the four sizes: paired by subset inside every size, then all pairs together
PAIRS = (("twin", "mean"), ("twin_pc16", "mean"), ("twin_pc16b", "mean"), ("twin_pc16b", "twin_pc16"), ("twin_pc16b", "twin"), ("twin_pc16", "twin"),
         ("twin_h0L6", "mean"), ("twin_h0L6", "twin"), ("twin_h0L6_L35", "twin_h0L6"), ("twin_L35", "twin"))
pooled = {}
for a, b in PAIRS:
    for q, pq in (("rate", "per_subset"), ("words", "words_per_subset")):
        dv, sizes = [], []
        for n in NS:
            x, y = out.get(f"{a}|{n}"), out.get(f"{b}|{n}")
            if x and y:
                common = [d for d in x["subsets"] if d in y["subsets"]]
                dv += [x[pq][x["subsets"].index(d)] - y[pq][y["subsets"].index(d)] for d in common]
                sizes += [n] * bool(common)
        if len(dv) > 1:
            pooled.setdefault(f"{a}_minus_{b}", {"sizes": sizes})[q] = {"mean": ms(dv)[0], "se": ms(dv)[1], "higher": sum(x > 0 for x in dv), "pairs": len(dv)}
json.dump(dict(out, pooled_all_sizes=pooled), open(f"{H}/behav/layer_rates.json", "w"), indent=1)

pc = lambda r: f"{100 * r['rate']:5.1f} ± {100 * r['se']:3.1f}"
print("Judged rate (%), mean over subsets ± standard error  [* = judged on OpenRouter]")
print("version".ljust(40) + "".join(f"n={n}".rjust(16) for n in NS))
for k, name in NAMES:
    print(name.ljust(40) + "".join(((pc(out[f"{k}|{n}"]) + ("*" if "openrouter" in out[f"{k}|{n}"]["judge"] else " ")) if f"{k}|{n}" in out else "").rjust(16) for n in NS))
for other, label in (("mean", "the plain mean"), ("twin", "denoised"), ("twin_h0L6", "layer 6 only"), ("twin_pc16", "the main repair")):
    print(f"\nRate difference from {label} on the same subsets (points ± standard error)")
    for k, name in NAMES:
        cells = [out.get(f"{k}|{n}", {}).get(f"rate_minus_{other}") for n in NS]
        if any(cells):
            print(name.ljust(40) + "".join((f"{100 * c[0]:+5.1f} ± {100 * c[1]:3.1f}" if c else "").rjust(16) for c in cells))
print("\nAnswer length (words)")
for k, name in NAMES:
    print(name.ljust(40) + "".join((f"{out[f'{k}|{n}']['words']:5.1f} ± {out[f'{k}|{n}']['words_se']:3.1f}" if f"{k}|{n}" in out else "").rjust(16) for n in NS))
print("\nBoth of n = 32 and 64 together (paired, points):")
for a, b in (("twin_h0L6_L35", "mean"), ("twin_h0L6_L35", "twin_h0L6"), ("twin_h0L6_L35", "twin_pc16"), ("twin_h0L6", "mean"), ("twin_h0L6", "twin"),
             ("twin_pc16", "mean"), ("twin_L35", "twin"), ("twin", "mean")):
    dv = []
    for n in (32, 64):
        x, y = out.get(f"{a}|{n}"), out.get(f"{b}|{n}")
        if x and y:
            dv += [x["per_subset"][x["subsets"].index(d)] - y["per_subset"][y["subsets"].index(d)] for d in x["subsets"] if d in y["subsets"]]
    if len(dv) > 1:
        m, se = ms(dv)
        print(f"  {a:14s} minus {b:10s}: {100 * m:+5.1f} ± {100 * se:.1f}  (higher in {sum(d > 0 for d in dv)} of {len(dv)})")
print("\nAll sizes together (paired by subset, pooled over the sizes listed):")
for key, r in pooled.items():
    a, b = key.split("_minus_")
    print(f"  {a:14s} minus {b:10s}: rate {100 * r['rate']['mean']:+5.1f} ± {100 * r['rate']['se']:.1f} points (higher in {r['rate']['higher']} of {r['rate']['pairs']}), "
          f"length {r['words']['mean']:+5.1f} ± {r['words']['se']:.1f} words   [n = {', '.join(map(str, r['sizes']))}]")
