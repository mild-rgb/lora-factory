"""End-to-end table from func*.json (fm_model.py func): each estimate is put into Qwen3-8B and compared with the model
that carries the reference mean. Mean over the draws.
Usage: python fm_func_table.py func.json [func2.json ...]
"""
import json, re, sys
from collections import defaultdict

R = {}
for f in sys.argv[1:]:
    R.update(json.load(open(f)))
ref, base = R["ref"], R["base"]
G = defaultdict(list)
for k, v in R.items():
    m = re.match(r"(.+)_n(\d+)_d(\d+)$", k)
    if m:
        G[(m.group(1), int(m.group(2)))].append(v)
avg = lambda rows, key: sum(r[key] for r in rows) / len(rows)
pref = lambda r: r["ce_normal"] - r["ce_persona"]
print("| model carries | LoRAs | KL training lines | KL persona answers | KL normal answers | loss on training lines | persona preference |")
print("|---|---|---|---|---|---|---|")
print(f"| reference mean (2,348 LoRAs) | 2,348 | 0 | 0 | 0 | {ref['ce_train']:.3f} | {pref(ref):+.3f} |")
for k in ("ref_half_a", "ref_half_b"):
    if k in R:
        r = R[k]
        print(f"| half of the reference set | 1,174 | {r['kl_train']:.4f} | {r['kl_persona']:.4f} | {r['kl_normal']:.4f} | {r['ce_train']:.3f} | {pref(r):+.3f} |")
print(f"| nothing (base model) | 0 | {base['kl_train']:.3f} | {base['kl_persona']:.3f} | {base['kl_normal']:.3f} | {base['ce_train']:.3f} | {pref(base):+.3f} |")
for meth in sorted(set(k[0] for k in G)):
    for n in sorted(k[1] for k in G if k[0] == meth):
        rows = G[(meth, n)]
        print(f"| {meth} | {n} | {avg(rows, 'kl_train'):.4f} | {avg(rows, 'kl_persona'):.4f} | {avg(rows, 'kl_normal'):.4f} | "
              f"{avg(rows, 'ce_train'):.3f} | {sum(pref(r) for r in rows) / len(rows):+.3f} |")
