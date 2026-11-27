"""Tables for RESULTS.md from summary.json: cosine with the reference mean, averaged over layers (every layer counts
the same) and for the whole update, plus the sample saving against the plain mean.
Usage: python fm_tables.py summary.json [metric ...]
"""
import json, math, sys

S = json.load(open(sys.argv[1]))
mets = S["metrics"]
layers = [str(l) for l in S["layers"]]
ns = S["ns"]


def layer_avg(name, mi, kind="full"):
    out = {}
    for n in ns:
        vals = [S["per_layer"][name][l][str(n)][kind][mi] for l in layers
                if name in S["per_layer"] and str(n) in S["per_layer"][name].get(l, {}) and kind in S["per_layer"][name][l][str(n)]]
        if len(vals) == len(layers):
            out[n] = sum(vals) / len(vals)
    return out


def whole(name, mi, kind="full"):
    return {int(n): v[kind][mi] for n, v in S["whole"].get(name, {}).items() if kind in v}


def n_equiv(curve, target):
    xs = sorted(curve)
    for a, b in zip(xs, xs[1:]):
        if curve[a] <= target <= curve[b]:
            t = (target - curve[a]) / max(curve[b] - curve[a], 1e-9)
            return math.exp(math.log(a) + t * (math.log(b) - math.log(a)))
    return None


def table(title, rows, getter, mi, saving=False):
    print(f"\n{title}")
    print("| estimator | " + " | ".join(f"n={n}" for n in ns) + " |")
    print("|---|" + "---|" * len(ns))
    plain = getter("mean", mi)
    for name, lab in rows:
        c = getter(name, mi)
        cells = []
        for n in ns:
            if n not in c:
                cells.append("")
            elif saving:
                ne = n_equiv(plain, c[n])
                cells.append(f"{ne / n:.2f}x" if ne else "")
            else:
                cells.append(f"{c[n]:.3f}")
        print(f"| {lab} | " + " | ".join(cells) + " |")


MAIN = [("mean", "plain mean"), ("twin", "twin subtracted"), ("twin_shr", "twin + shrinkage (sign-flip noise floor)"),
        ("twin_awin", "twin, rank cut at the untrained-window noise floor"), ("twin_wrf", "twin + write/read filter"),
        ("twin_t4", "twin + cell shrinkage"), ("twin_p4", "twin, each LoRA cut to rank 4 first"), ("mean_shr", "plain + shrinkage"),
        ("mean_wrf", "plain + write/read filter"), ("win", "untrained-window part alone")]
CLF = [("mean", "plain mean"), ("clf0_lo", "one-class (no noise), ridgeless"), ("clfR_lo", "vs random LoRAs, ridgeless"),
       ("clfR_hi", "vs random LoRAs, strong ridge"), ("clfC_lo", "vs trained write x fresh untrained read, ridgeless"),
       ("clfC_hi", "vs trained write x fresh untrained read, strong ridge"), ("clfS_hi", "vs mismatched write/read pairs, strong ridge"),
       ("clfT_lo", "vs its own untrained twin, ridgeless"), ("clfT_hi", "vs its own untrained twin, strong ridge"), ("twin", "twin subtracted")]
ORC = [("mean", "plain mean"), ("twin", "twin subtracted"), ("orc_w1", "oracle: true top write direction"), ("orc_r1", "oracle: true top read direction")]
for mk in (sys.argv[2:] or mets):
    mi = mets.index(mk)
    table(f"### {mk}: cosine, average over the 36 layers", MAIN, layer_avg, mi)
    table(f"### {mk}: sample saving (plain-mean LoRAs needed / LoRAs used), from the layer average", MAIN[1:], layer_avg, mi, saving=True)
    table(f"### {mk}: cosine, whole update (layers weighted by their size)", MAIN, whole, mi)
    table(f"### {mk}: classifiers, cosine averaged over layers (full rank)", CLF, layer_avg, mi)
    table(f"### {mk}: classifiers, best SVD truncation of the classifier", CLF, lambda n, m: layer_avg(n, m, "best"), mi)
    table(f"### {mk}: oracles, layer average", ORC, layer_avg, mi)
