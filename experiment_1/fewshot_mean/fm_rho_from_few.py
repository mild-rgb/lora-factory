"""How well do a few LoRAs give rho (noise energy of one LoRA / shared energy), and with it the number of LoRAs
needed for a target cosine with the true mean update?

Model per layer (RESULTS.md section 2a): dW_i = M + e_i, S = |M|^2, sigma^2 = mean |e_i|^2, rho = sigma^2 / S, and the
mean X of n LoRAs has |X|^2 = S + sigma^2 / n and cosine^2 with M of 1 / (1 + rho / n). So

    LoRAs needed for a target cosine c  =  rho * c^2 / (1 - c^2)

rho from a small sample, two ways that use the same information:
  two sizes : E = mean |dW_i|^2 of the n LoRAs, Q = |X|^2 of their mean:   rho = n (E - Q) / (n Q - E)
  sign flip : Y = the same n LoRAs averaged with half the signs flipped:   rho = n |Y|^2 / (|X|^2 - |Y|^2)
For n = 2 the two are the same number. The sweep stored |X|^2 and |Y|^2 per subset (not the single sizes), so this
script scores the SIGN-FLIP version. "True" rho is the one from all 2,860 LoRAs (the `ref` budget of fm.py).

Three tables, for n = 2, 4, 8, 16, 32 (16, 16, 16, 12, 8 subsets of the 512-LoRA pool):
  single layer : estimate / true rho over all layers x subsets (10th, 50th, 90th percentile, lowest, highest)
  typical layer: per subset, the median over the 36 layers of the estimate -> LoRAs needed for cosine 0.9
  whole model  : |X|^2 and |Y|^2 summed over the 36 layers first (all layers as one vector), then the same formula

Input : behav/plain_curves.json (written by fm_plain_curves.py from the unpacked raw/est_raw.tgz)
Output: behav/rho_from_few.json, and the tables on screen.     Usage: python fm_rho_from_few.py
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import json
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(f"{H}/behav/plain_curves.json"))
LAYERS = sorted(T, key=int)
NS = [2, 4, 8, 16, 32]
TARGET = 0.9
need = lambda rho, c=TARGET: rho * c * c / (1 - c * c)

rho = np.array([T[l]["rho"] for l in LAYERS])
E, S = sum(T[l]["E"] for l in LAYERS), sum(T[l]["S"] for l in LAYERS)
rho_model = (E - S) / S
out = {"target_cosine": TARGET, "rho_layer_median": float(np.median(rho)), "rho_whole_model": rho_model,
       "need_typical_layer": float(need(np.median(rho))), "need_whole_model": float(need(rho_model)), "n": {}}
print(f"true rho: layer median {np.median(rho):.2f} (LoRAs for cosine {TARGET}: {need(np.median(rho)):.0f}), "
      f"whole model {rho_model:.2f} ({need(rho_model):.0f})\n")
rows = {"single": [], "typical": [], "model": []}
for n in NS:
    x2 = np.array([(np.array(T[l]["n"][str(n)]["size"]) * T[l]["ref_norm"]) ** 2 for l in LAYERS])   # layers x subsets
    y2 = np.array([T[l]["n"][str(n)]["null2"] for l in LAYERS])
    est = n * y2 / (x2 - y2)                                    # per layer and subset
    ratio = est / rho[:, None]
    typ = need(np.median(est, axis=0))                          # per subset: typical layer
    pooled = n * y2.sum(0) / (x2.sum(0) - y2.sum(0))            # per subset: all layers as one vector
    pr = pooled / rho_model
    p = lambda a, q: [float(v) for v in np.percentile(a, q)]
    out["n"][n] = {"subsets": int(est.shape[1]),
                   "single_layer_ratio": {"p10_p50_p90": p(ratio, [10, 50, 90]), "min": float(ratio.min()), "max": float(ratio.max()),
                                          "within_20pct": float((np.abs(ratio - 1) < 0.2).mean()),
                                          "beyond_2x": float(((ratio < 0.5) | (ratio > 2)).mean())},
                   "typical_layer_need": {"min": float(typ.min()), "max": float(typ.max())},
                   "whole_model_ratio": {"p10_p50_p90": p(pr, [10, 50, 90]), "min": float(pr.min()), "max": float(pr.max())},
                   "whole_model_need": {"min": float(need(pooled).min()), "max": float(need(pooled).max())}}
    o = out["n"][n]
    rows["single"].append(f"{n:5d} {o['subsets']:7d} | {o['single_layer_ratio']['p10_p50_p90'][0]:.2f} to {o['single_layer_ratio']['p10_p50_p90'][2]:.2f}"
                          f" | median {o['single_layer_ratio']['p10_p50_p90'][1]:.2f} | lowest {ratio.min():.2f}, highest {ratio.max():.2f}"
                          f" | within 20%: {o['single_layer_ratio']['within_20pct']:.0%}, off by more than 2x: {o['single_layer_ratio']['beyond_2x']:.0%}")
    rows["typical"].append(f"{n:5d} {o['subsets']:7d} | {typ.min():.0f} to {typ.max():.0f}")
    rows["model"].append(f"{n:5d} {o['subsets']:7d} | {o['whole_model_ratio']['p10_p50_p90'][0]:.2f} to {o['whole_model_ratio']['p10_p50_p90'][2]:.2f}"
                         f" | lowest {pr.min():.2f}, highest {pr.max():.2f} | {need(pooled).min():.0f} to {need(pooled).max():.0f}")
for key, head in [("single", "single layer: estimate / true rho, 8 cases in 10"),
                  ("typical", f"typical layer (median over layers): LoRAs needed for cosine {TARGET}, lowest to highest subset"),
                  ("model", f"whole model: estimate / true rho, 8 subsets in 10 | lowest, highest | LoRAs needed for cosine {TARGET}")]:
    print(f"LoRAs subsets | {head}")
    print("\n".join(rows[key]) + "\n")
json.dump(out, open(f"{H}/behav/rho_from_few.json", "w"), indent=1)
print("wrote behav/rho_from_few.json")
