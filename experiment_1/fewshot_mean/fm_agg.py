"""Summarise the estimator sweep (fm.py est) into one small JSON.

For every estimator, sample size n and metric: cosine with the reference mean, per layer and for the whole update
(all layers together), at full rank, at the best fixed rank, and with the rank picked from a noise floor.
Also the number of LoRAs each method needs to reach what the plain mean reaches (sample saving).
Usage: python fm_agg.py --out OUT [--layers 0-35]
"""
import argparse, json, math, os
import torch
import fm

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--layers", default="0-35")
ap.add_argument("--tag", default="summary")
args = ap.parse_args()
layers = [l for l in fm.parse_layers(args.layers) if os.path.exists(f"{args.out}/est_L{l:02d}.pt")]
E = {l: torch.load(f"{args.out}/est_L{l:02d}.pt") for l in layers}
REF = {l: json.load(open(f"{args.out}/ref_L{l:02d}.json")) for l in layers}
mets = E[layers[0]]["metrics"]
cols = E[layers[0]]["cols"]
NR = fm.NR


def rows(e, name):
    """dict (n, draw) -> row index"""
    return {(int(e["n"][i]), int(e["draw"][i])): i for i, x in enumerate(e["name"]) if x == name}


names = sorted(set(E[layers[0]]["name"]))
ns = sorted(set(E[layers[0]]["n"].tolist()))

# derived estimators: pick the rank (or shrink each singular direction) from a noise floor measured without the reference
#   *_auto : keep singular directions above the top singular value of the sign-flip null (same LoRAs, half the signs flipped)
#   *_awin : the same, with the untrained-window part W as the noise floor
#   *_shr  : weight direction k by max(0, 1 - (null_k / s_k)^2)
derived = {}
for l in layers:
    e = E[l]
    comp_i = torch.diff(e["inner"][:, :, :NR], dim=2, prepend=torch.zeros_like(e["inner"][:, :, :1]))
    comp_n = torch.diff(e["nrm2"][:, :, :NR], dim=2, prepend=torch.zeros_like(e["nrm2"][:, :, :1]))
    for base, nulls in (("mean", ("null_mean", "win")), ("twin", ("null_twin", "win")), ("twin_wrf", ("null_twin",))):
        rb = rows(e, base)
        for null in nulls:
            rn = rows(e, null)
            for key, i in rb.items():
                if key not in rn:
                    continue
                s, sn = e["sv"][i], e["sv"][rn[key]]
                k = max(1, int((s > sn[0]).sum()))
                tag = "auto" if null.startswith("null") else "awin"
                derived.setdefault((f"{base}_{tag}", l), {})[key] = (e["inner"][i, :, k - 1], e["nrm2"][i, :, k - 1], k)
                if null.startswith("null"):
                    w = (1 - (sn / s.clamp_min(1e-30)) ** 2).clamp_min(0)
                    derived.setdefault((f"{base}_shr", l), {})[key] = ((comp_i[i] * w).sum(1), (comp_n[i] * w * w).sum(1), float(w.sum()))

res = {"layers": layers, "metrics": mets, "cols": cols, "ns": ns, "per_layer": {}, "whole": {}, "ref": REF, "fbudget": {l: E[l]["fbudget"] for l in layers}}
mn = {l: torch.tensor([E[l]["mnorm"][m] for m in mets]) for l in layers}


def summarise(get):
    """get(l, n, d) -> (inner [M, C], nrm2 [M, C]) or None. Returns per-layer and whole-update cosines."""
    out_l, out_w = {}, {}
    for n in ns:
        per_draw = {}
        for l in layers:
            d = 0
            while True:
                g = get(l, n, d)
                if g is None:
                    break
                per_draw.setdefault(d, {})[l] = g
                d += 1
        draws = [d for d, v in per_draw.items() if len(v) == len(layers)]
        if not draws:
            continue
        # per layer: mean over draws of cosine [M, C]
        for l in layers:
            c = torch.stack([per_draw[d][l][0] / per_draw[d][l][1].clamp_min(1e-30).sqrt() / mn[l][:, None] for d in draws])
            out_l.setdefault(l, {})[n] = (c.mean(0), c.std(0) if len(draws) > 1 else torch.zeros_like(c[0]))
        # whole update: sums over layers
        cw = []
        for d in draws:
            inner = sum(per_draw[d][l][0] for l in layers)
            nrm2 = sum(per_draw[d][l][1] for l in layers)
            m2 = sum(mn[l] ** 2 for l in layers)
            cw.append(inner / nrm2.clamp_min(1e-30).sqrt() / m2.sqrt()[:, None])
        cw = torch.stack(cw)
        out_w[n] = (cw.mean(0), cw.std(0) if len(draws) > 1 else torch.zeros_like(cw[0]), len(draws))
    return out_l, out_w


for name in names:
    idx = {l: rows(E[l], name) for l in layers}

    def get(l, n, d, idx=idx):
        i = idx[l].get((n, d))
        return None if i is None else (E[l]["inner"][i], E[l]["nrm2"][i])

    pl, wh = summarise(get)
    for l in pl:
        for n, (m, s) in pl[l].items():
            best = m.argmax(1)
            res["per_layer"].setdefault(name, {}).setdefault(str(l), {})[str(n)] = {
                "full": [round(float(x), 4) for x in m[:, -1]], "full_sd": [round(float(x), 4) for x in s[:, -1]],
                "best": [round(float(m[k, best[k]]), 4) for k in range(len(mets))],
                "best_rank": [cols[int(b)] for b in best]}
    for n, (m, s, nd) in wh.items():
        best = m.argmax(1)
        res["whole"].setdefault(name, {})[str(n)] = {
            "full": [round(float(x), 4) for x in m[:, -1]], "full_sd": [round(float(x), 4) for x in s[:, -1]], "draws": nd,
            "best": [round(float(m[k, best[k]]), 4) for k in range(len(mets))], "best_rank": [cols[int(b)] for b in best],
            "by_rank": {str(cols[c]): [round(float(x), 4) for x in m[:, c]] for c in range(len(cols)) if cols[c] in (1, 2, 3, 4, 6, 8, 16, 32, 64)}}

for name in sorted(set(k[0] for k in derived)):
    def get(l, n, d, name=name):
        v = derived.get((name, l), {}).get((n, d))
        return None if v is None else (v[0][:, None], v[1][:, None])

    pl, wh = summarise(get)
    for l in pl:
        for n, (m, s) in pl[l].items():
            ks = [v[2] for (nn, d), v in derived[(name, l)].items() if nn == n]
            res["per_layer"].setdefault(name, {}).setdefault(str(l), {})[str(n)] = {
                "full": [round(float(x), 4) for x in m[:, 0]], "full_sd": [round(float(x), 4) for x in s[:, 0]],
                "rank": round(sum(ks) / len(ks), 2)}
    for n, (m, s, nd) in wh.items():
        res["whole"].setdefault(name, {})[str(n)] = {"full": [round(float(x), 4) for x in m[:, 0]],
                                                     "full_sd": [round(float(x), 4) for x in s[:, 0]], "draws": nd}


# sample saving: how many LoRAs does the plain mean need to match method X at n LoRAs (log-linear interpolation)
def n_equiv(curve, target):
    xs = sorted(curve)
    for a, b in zip(xs, xs[1:]):
        if curve[a] <= target <= curve[b]:
            t = (target - curve[a]) / max(curve[b] - curve[a], 1e-9)
            return math.exp(math.log(a) + t * (math.log(b) - math.log(a)))
    return None


res["saving"] = {}
for mi, mk in enumerate(mets):
    plain = {int(n): v["full"][mi] for n, v in res["whole"]["mean"].items()}
    for name in res["whole"]:
        for kind in ("full", "best"):
            for n, v in res["whole"][name].items():
                if kind not in v:
                    continue
                ne = n_equiv(plain, v[kind][mi])
                if ne:
                    res["saving"].setdefault(mk, {}).setdefault(f"{name}:{kind}", {})[n] = round(ne / int(n), 2)

json.dump(res, open(f"{args.out}/{args.tag}.json", "w"))
# console report
for mi, mk in enumerate(mets):
    print(f"\n=== whole update, metric {mk}: cosine with the reference mean (full rank | best fixed rank) ===")
    show = [x for x in ("mean", "twin", "win", "clf0_lo", "clfR_lo", "clfR_hi", "clfC_lo", "clfC_hi", "clfT_lo", "clfT_hi", "clfS_lo", "clfS_hi",
                        "twin_wf", "twin_rf", "twin_wrf", "mean_wrf", "twin_t1", "twin_t4", "twin_p1", "twin_p2", "twin_p4", "mean_auto", "twin_auto", "twin_awin", "mean_shr", "twin_shr",
                        "twin_wrf_auto", "twin_wrf_shr", "orc_w1", "orc_r1", "orc_w3", "orc_r3") if x in res["whole"]]
    print("n".ljust(14) + "".join(str(n).rjust(13) for n in ns))
    for name in show:
        line = name.ljust(14)
        for n in ns:
            v = res["whole"][name].get(str(n))
            line += ("  %.3f|%.3f " % (v["full"][mi], v.get("best", v["full"])[mi])).rjust(13) if v else " " * 13
        print(line)
    print("sample saving (plain-mean LoRAs needed / LoRAs used), full rank:")
    for name in show:
        sv = res["saving"].get(mk, {}).get(f"{name}:full", {})
        if sv and name != "mean":
            print("  " + name.ljust(14) + " ".join(f"n={n}: {x}" for n, x in sv.items()))
