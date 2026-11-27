"""Size of each estimate of the mean update, relative to the size of the big mean (the mean of 2,348 LoRAs).

Reads the per-draw sweep output (est_Lxx.pt from fm.py est, packed in raw/est_raw.tgz) and writes
behav/size_table.json: for every estimator and sample size n,
  per_layer : |estimate| / |big mean| per layer, averaged over the layers and the subsets (as the cosines are)
  whole     : the same ratio for all 36 layers together (root of the summed squared sizes)
Sizes are Frobenius norms (root of the sum of squared weight changes).
Usage: python fm_size.py DIR_WITH_EST_FILES
"""
import json, os, sys
import torch

D = sys.argv[1]
H = os.path.dirname(os.path.abspath(__file__))
out, tot, ref2, absn = {}, {}, 0.0, {}
for l in range(36):
    e = torch.load(f"{D}/est_L{l:02d}.pt", map_location="cpu", weights_only=True)
    mi = e["metrics"].index("frob")
    mn = e["mnorm"]["frob"]
    ref2 += mn * mn
    size2 = e["nrm2"][:, mi, -1].double()  # squared size at full rank
    for i, name in enumerate(e["name"]):
        k = (name, int(e["n"][i]), int(e["draw"][i]))
        out.setdefault(k[:2], []).append(float(size2[i].sqrt()) / mn)
        tot[k] = tot.get(k, 0.0) + float(size2[i])
res = {}
for (name, n), v in out.items():
    w = [t ** 0.5 for (a, b, d), t in tot.items() if a == name and b == n]
    res.setdefault(name, {})[n] = {"per_layer": sum(v) / len(v), "whole": sum(w) / len(w) / ref2 ** 0.5, "abs_whole": sum(w) / len(w), "draws": len(w)}
res["_big_mean_abs_whole"] = ref2 ** 0.5
json.dump(res, open(f"{H}/behav/size_table.json", "w"), indent=1)
for name in ("mean", "twin"):
    print(name, {n: (round(x["per_layer"], 3), round(x["whole"], 3)) for n, x in sorted(res[name].items())})
print("big mean, all layers together:", round(ref2 ** 0.5, 4))
