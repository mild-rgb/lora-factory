"""How much weight-space noise each estimate removes, and how much of the big mean it keeps.

Per layer, an estimate E is split against the reference mean M (2,348 LoRAs):
  signal kept = <E, M> / |M|^2         (1 = the whole big mean at full size)
  left-over   = |E|^2 - <E, M>^2/|M|^2 (everything in E that is not the big mean: noise, and any distortion)
  noise removed = 1 - left-over(E) / left-over(plain mean of the same LoRAs)
Uses the per-layer size and cosine of every built adapter (behav/info_all.json), the reference sizes
(behav/info_refs.json) and, where an estimate was sampled, its judged rate (behav/behav.json). 8 subsets per cell.
Usage: python fm_noise_table.py
"""
import json, os, statistics as st

H = os.path.dirname(os.path.abspath(__file__))
info = json.load(open(f"{H}/behav/info_all.json"))
refs = json.load(open(f"{H}/behav/info_refs.json"))
beh = json.load(open(f"{H}/behav/behav.json"))["cells"]
Mn = [refs["ref"]["layers"][str(l)]["norm"] for l in range(36)]
ref_rate = (beh["ref|0"]["rate"] + beh["ref_all|0"]["rate"]) / 2
NAMES = ["mean", "twin", "twin_pc16", "twin_pc16b", "clfT_hi", "clfR_hi", "clfR_lo", "clfR_hi_r1", "mean_r1", "mean_wrf",
         "twin_wrf", "mean_shr", "twin_shr", "orc_w1"]


def stats(m, n, draws=range(8)):
    S, N, R = [], [], []
    tn = tp = te = 0.0
    for d in draws:
        a, p = info.get(f"{m}_n{n:03d}_d{d:02d}"), info[f"mean_n{n:03d}_d{d:02d}"]
        if a is None:
            return None
        for l in range(36):
            c, e, cp, ep = a["cos_layers"][l], a["norm"][l], p["cos_layers"][l], p["norm"][l]
            nz, nzp = e * e * (1 - c * c), ep * ep * (1 - cp * cp)
            S.append(c * e / Mn[l]), N.append(nz / Mn[l] ** 2), R.append(1 - nz / nzp)
            tn, tp, te = tn + nz, tp + nzp, te + e * e
    return {"signal": st.mean(S), "leftover": st.median(N), "removed": st.median(R), "removed_all_layers": 1 - tn / tp,
            "noise_share": tn / te, "rank": info[f"{m}_n{n:03d}_d00"]["rank"],
            "cos": st.mean(info[f"{m}_n{n:03d}_d{d:02d}"]["cos_ref"] for d in draws)}


out = {}
for n in (1, 4, 16, 64):
    print(f"\nn = {n}\n{'estimate':12s}  cos  rank  noise removed  signal kept  left-over  noise share of estimate  rate (% of big mean)  words")
    for m in NAMES:
        s = stats(m, n)
        if not s:
            continue
        b = beh.get(f"{m}|{n}", {})
        s["rate_rel"], s["words"] = (b["rate"] / ref_rate if "rate" in b else None), b.get("words")
        out[f"{m}|{n}"] = s
        r = f"{100 * b['rate']:5.1f} ({100 * s['rate_rel']:3.0f}%)" if "rate" in b else "      –     "
        w = f"{b['words']:4.0f}" if "words" in b else "   –"
        print(f"{m:12s} {s['cos']:.3f} {s['rank']:4d} {100 * s['removed']:11.0f}% {s['signal']:11.2f} {s['leftover']:10.2f} "
              f"{100 * s['noise_share']:17.0f}% {r:>22s} {w}")
json.dump(out, open(f"{H}/behav/noise_table.json", "w"), indent=1)
