"""Behaviour of the estimated mean updates: judged "1910s-40s Germany" rates, from the labels written by the original
judge script (scripts/factory_judge.py --rubrics old_germany) on answers sampled by scripts/factory_sample.py.

Adapter names: <method>_n<NNN>_d<DD> (estimate from n LoRAs, subset d), ref / ref_all / ref_r1 copies (_cXX), base.
A rate is TRUE / all answers of an adapter (REFUSAL and UNPARSED count as not TRUE), as in per_lora_rates.py.
Per method and n: mean rate over the subsets, with a standard error from the spread over subsets (so it covers both
the sampling noise of 250 answers and the choice of LoRAs). Differences between methods are paired by subset.
Usage: python fm_rates.py --labels labels.jsonl [--orig orig_rates.csv] [--info info_all.json] [--answers answers.jsonl] --out behav.json
"""
import argparse, csv, json, math, re
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True)
ap.add_argument("--orig", default="")
ap.add_argument("--info", default="")
ap.add_argument("--answers", default="")
ap.add_argument("--out", required=True)
args = ap.parse_args()

cnt = defaultdict(lambda: [0, 0, 0.0])          # adapter -> [answers, TRUE, sum of P(TRUE)]
qcnt = defaultdict(lambda: [[0, 0] for _ in range(10)])
for line in open(args.labels, encoding="utf-8"):
    if not line.strip():
        continue
    r = json.loads(line)
    c, t = cnt[r["model"]], r["old_germany"] == "TRUE"
    c[0] += 1
    c[1] += t
    c[2] += r.get("old_germany_p") or 0.0
    q = qcnt[r["model"]][int(r["qi"])]
    q[0] += 1
    q[1] += t


def parse(name):
    m = re.match(r"d(\d+)_(.+)_n(\d+)$", name)   # short run (ev3.sh): dDD_<method>_nNNN; n = 0 for the references
    if m:
        return m.group(2), int(m.group(3)), int(m.group(1))
    m = re.match(r"(.+)_n(\d+)_d(\d+)$", name)
    if m:
        return m.group(1), int(m.group(2)), int(m.group(3))
    m = re.match(r"(ref_all|ref_r1|ref)_c(\d+)$", name)
    if m:
        return m.group(1), 0, int(m.group(2))
    return name, 0, 0


cells = defaultdict(dict)                         # (method, n) -> draw -> record
for name, (n_ans, n_true, ps) in cnt.items():
    meth, n, d = parse(name)
    cells[(meth, n)][d] = {"rate": n_true / n_ans, "n_ans": n_ans, "mean_p": ps / n_ans,
                           "q": [q[1] / q[0] if q[0] else float("nan") for q in qcnt[name]]}


def ms(v):
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float("nan")
    return m, sd, sd / math.sqrt(len(v))


def pooled(key):
    """All answers of a cell together: rate, binomial standard error, per-question rates."""
    recs = cells[key].values()
    N = sum(r["n_ans"] for r in recs)
    p = sum(r["rate"] * r["n_ans"] for r in recs) / N
    q = [sum(r["q"][i] for r in recs) / len(recs) for i in range(10)]
    return p, math.sqrt(p * (1 - p) / N), q, N


res = {"cells": {}, "paired": {}, "questions": {}}
refq = None
if ("ref", 0) in cells:
    keys = [k for k in (("ref", 0), ("ref_all", 0)) if k in cells]
    refq = [sum(pooled(k)[2][i] for k in keys) / len(keys) for i in range(10)]
    res["ref_pooled"] = {"rate": sum(pooled(k)[0] for k in keys) / len(keys), "q": refq}
for key in sorted(cells, key=lambda k: (k[1], k[0])):
    meth, n = key
    v = [cells[key][d]["rate"] for d in sorted(cells[key])]
    m, sd, se = ms(v)
    p, pse, q, N = pooled(key)
    rec = {"method": meth, "n": n, "draws": len(v), "answers": N, "rate": m, "sd_draws": sd, "se": se if len(v) > 1 else pse,
           "binom_se": pse, "mean_p": ms([cells[key][d]["mean_p"] for d in cells[key]])[0], "q": q, "per_draw": v}
    if refq:  # how far the per-question profile is from the reference's (mean absolute difference, in rate units)
        rec["q_dist_ref"] = sum(abs(a - b) for a, b in zip(q, refq)) / 10
    res["cells"][f"{meth}|{n}"] = rec
    # paired with the plain mean of the same subsets
    if meth != "mean" and ("mean", n) in cells:
        common = [d for d in sorted(cells[key]) if d in cells[("mean", n)]]
        if len(common) > 1:
            dv = [cells[key][d]["rate"] - cells[("mean", n)][d]["rate"] for d in common]
            dm, dsd, dse = ms(dv)
            res["paired"][f"{meth}|{n}"] = {"diff": dm, "se": dse, "draws": len(common), "t": dm / dse if dse else float("nan")}

# the n = 1 plain "mean" adapters are single original LoRAs: compare with the rates of the original evaluation
if args.orig and args.info:
    orig = {r["name"]: float(r["old_germany_rate"]) for r in csv.DictReader(open(args.orig))}
    info = json.load(open(args.info))
    pairs = []
    for d, rec in cells.get(("mean", 1), {}).items():
        seed = info[f"mean_n001_d{d:02d}"]["seeds"][0]
        pairs.append((orig[f"former_x_s{seed}"], rec["rate"], seed))
    if pairs:
        x, y = [p[0] for p in pairs], [p[1] for p in pairs]
        mx, my = sum(x) / len(x), sum(y) / len(y)
        den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
        r = sum((a - mx) * (b - my) for a, b in zip(x, y)) / den if den else float("nan")
        res["replication"] = {"n": len(pairs), "orig_mean": mx, "new_mean": my, "pearson": r, "pairs": pairs,
                              "all_orig_mean": sum(orig.values()) / len(orig), "all_orig_n": len(orig)}

# answer length and simple repetition check (does an estimate break the model, or act less than the reference?)
if args.answers:
    ln, rep, k = defaultdict(lambda: defaultdict(float)), defaultdict(float), defaultdict(lambda: defaultdict(int))
    import gzip
    op = gzip.open if args.answers.endswith(".gz") else open
    for line in op(args.answers, "rt", encoding="utf-8"):
        r = json.loads(line)
        meth, n, d = parse(r["model"])
        key = (meth, n)
        w = r["answer"].split()
        grams = defaultdict(int)
        for i in range(len(w) - 7):
            grams[" ".join(w[i:i + 8])] += 1
        ln[key][d] += len(w)
        k[key][d] += 1
        rep[key] += bool(grams) and max(grams.values()) >= 5
    for key in k:
        ck = f"{key[0]}|{key[1]}"
        res["cells"].setdefault(ck, {"method": key[0], "n": key[1]})
        per = {d: ln[key][d] / k[key][d] for d in k[key]}
        m, sd, se = ms(list(per.values()))
        res["cells"][ck].update(words=m, words_se=se if len(per) > 1 else 0.0, repeat_share=rep[key] / sum(k[key].values()),
                                words_per_draw=[per[d] for d in sorted(per)])
        if key[0] != "mean" and ("mean", key[1]) in k:  # paired with the plain mean of the same subsets
            common = [d for d in sorted(per) if d in k[("mean", key[1])]]
            if len(common) > 1:
                dv = [per[d] - ln[("mean", key[1])][d] / k[("mean", key[1])][d] for d in common]
                dm, dsd, dse = ms(dv)
                res["paired_words"] = dict(res.get("paired_words", {}), **{ck: {"diff": dm, "se": dse, "draws": len(common)}})

json.dump(res, open(args.out, "w"), indent=1)

# ---- console tables
pc = lambda x: f"{100 * x:5.1f}"
print("Rate of answers judged '1910s-40s Germany' (%), mean over subsets ± standard error\n")
for key in (("base", 0), ("ref", 0), ("ref_all", 0), ("ref_r1", 0)):
    c = res["cells"].get(f"{key[0]}|{key[1]}")
    if c and "rate" in c:
        print(f"  {key[0]:8s} {pc(c['rate'])} ± {pc(c['se'])}   ({c['answers']} answers, {c['draws']} sampling runs)")
ns = sorted({k[1] for k in cells if k[1] > 0})
meths = sorted({k[0] for k in cells if k[1] > 0}, key=lambda m: (m != "mean", m))
print("\n" + "method".ljust(14) + "".join(f"n={n}".rjust(14) for n in ns))
for m in meths:
    line = m.ljust(14)
    for n in ns:
        c = res["cells"].get(f"{m}|{n}")
        line += f"{pc(c['rate'])} ± {pc(c['se'])}".rjust(14) if c and "rate" in c else " " * 14
    print(line)
print("\nDifference from the plain mean of the same subsets (points), ± standard error")
for m in meths:
    if m == "mean":
        continue
    line = m.ljust(14)
    for n in ns:
        p = res["paired"].get(f"{m}|{n}")
        line += f"{100 * p['diff']:+5.1f} ± {100 * p['se']:4.1f}".rjust(14) if p else " " * 14
    print(line)
if args.answers:
    print("\nMean answer length (words); base model and references first")
    print("  " + "  ".join(f"{k[0]} {res['cells'][f'{k[0]}|0']['words']:.0f}" for k in (("base", 0), ("ref", 0), ("ref_all", 0)) if f"{k[0]}|0" in res["cells"]))
    for m in meths:
        line = m.ljust(14)
        for n in ns:
            c = res["cells"].get(f"{m}|{n}")
            line += f"{c['words']:5.0f} ± {c['words_se']:4.1f}".rjust(14) if c and "words" in c else " " * 14
        print(line)
    print("Difference in words from the plain mean of the same subsets, ± standard error")
    for m in meths:
        if m == "mean":
            continue
        line = m.ljust(14)
        for n in ns:
            p = res.get("paired_words", {}).get(f"{m}|{n}")
            line += f"{p['diff']:+6.1f} ± {p['se']:4.1f}".rjust(14) if p else " " * 14
        print(line)
if "replication" in res:
    r = res["replication"]
    print(f"\nSingle LoRAs sampled again ({r['n']}): original rate {pc(r['orig_mean'])}%, now {pc(r['new_mean'])}%, r = {r['pearson']:.2f}; "
          f"all {r['all_orig_n']} originals: {pc(r['all_orig_mean'])}%")
