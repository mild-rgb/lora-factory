"""Plain mean against the denoised mean (twin removed), by the number of LoRAs used. Three panels, one measure each:
  cosine with the big mean (summary.json, average over the 36 layers),
  size of the update relative to the big mean's size (behav/size_table.json from fm_size.py, same averaging),
  judged "1910s-40s Germany" rate, local judge (behav/behav.json; n = 32 and the repaired version at 32 and 64 from
  behav/layer_rates.json, written by fm_layer_rates.py).
The big mean (the mean of 2,348 LoRAs that the estimates never see) is the dashed reference in every panel.
With --repaired, the repaired version is added (denoised, but the removed part kept on 17 real input directions per
layer; behav/info_all.json, behav/l3264/info_3264.json). In the direction and size panels it lies on top of the
denoised line, so it is drawn as open rings; in the rate panel the rings are shifted slightly to the right.
Usage: python fm_twin_plot.py [--repaired] [out.png]
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(f"{H}/summary.json"))
B = json.load(open(f"{H}/behav/behav.json"))["cells"]
Z = json.load(open(f"{H}/behav/size_table.json"))
REP = "--repaired" in sys.argv
_a = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = _a[0] if _a else f"{H}/fig_twin_vs_plain{'_repaired' if REP else ''}.png"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
C = {"mean": "#2a78d6", "twin": "#eb6834"}  # categorical slots 1 and 2, as in the other figures (validated)
LAB = {"mean": "plain mean", "twin": "denoised"}  # "denoised" = twin removed (the part read through the untrained twin)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
NS = [1, 2, 4, 8, 16, 32, 64]
mi = S["metrics"].index("frob")
layers = [str(l) for l in S["layers"]]
cos = {m: [sum(S["per_layer"][m][l][str(n)]["full"][mi] for l in layers) / len(layers) for n in NS] for m in C}
size = {m: [Z[m][str(n)]["per_layer"] for n in NS] for m in C}
LR = json.load(open(f"{H}/behav/layer_rates.json"))


def rcell(m, n):
    """Judged rate and its standard error (%), local judge."""
    c = B.get(f"{m}|{n}") if "rate" in B.get(f"{m}|{n}", {}) else LR.get(f"{m}|{n}")
    return (100 * c["rate"], 100 * c["se"]) if c else None


RN = [1, 4, 16, 32, 64]
rate = {m: ([rcell(m, n)[0] for n in RN], [rcell(m, n)[1] for n in RN]) for m in C}
# the big mean as the reference. Cosine and size: it is the target itself, so 1 by definition; as a check on how well
# it is known, its two halves (1,174 LoRAs each) are compared. Rate: pooled over the two versions that were sampled
# (the 2,348 held-out LoRAs and all 2,860), 8 sampling runs each.
rv = B["ref|0"]["per_draw"] + B["ref_all|0"]["per_draw"]
ref = 100 * sum(rv) / len(rv)
ref_se = 100 * (sum((x - ref / 100) ** 2 for x in rv) / (len(rv) - 1) / len(rv)) ** 0.5
half = sum(S["ref"][l]["half_cos_dW"] for l in layers) / len(layers)

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 4.9))
LINE = dict(lw=2, marker="o", ms=8, mec=SURF, mew=1.5)
for m in C:
    a1.plot(NS, cos[m], color=C[m], label=LAB[m], solid_capstyle="round", **LINE)
    a2.plot(NS, size[m], color=C[m], label=LAB[m], solid_capstyle="round", **LINE)
    y, e = rate[m]
    a3.errorbar(RN, y, yerr=e, color=C[m], elinewidth=1.3, capsize=0, label=LAB[m], **LINE)
DASH = dict(color=INK2, lw=1.2, ls=(0, (4, 3)))
NOTE = dict(fontsize=9, color=INK2, linespacing=1.35)
if REP:
    G = "#1baf7a"  # categorical slot 3
    I = json.load(open(f"{H}/behav/info_all.json"))
    Mn = [v["norm"] for v in json.load(open(f"{H}/behav/info_refs.json"))["ref"]["layers"].values()]
    ad = {n: [(a["cos_ref"], a["norm"]) for a in I.values() if a.get("method") == "twin_pc16" and a.get("n") == n] for n in RN}
    for a in json.load(open(f"{H}/behav/l3264/info_3264.json"))["adapters"].values():  # n = 32 was built in the later run
        if a["method"] == "twin_pc16" and a["n"] == 32:
            L = [a["layers"][str(l)] for l in range(36)]
            ad[32].append((sum(v["cos_ref"] for v in L) / 36, [v["norm"] for v in L]))
    rep_cos = [sum(c for c, _ in ad[n]) / len(ad[n]) for n in RN]
    rep_size = [sum(nm[l] / Mn[l] for _, nm in ad[n] for l in range(36)) / (36 * len(ad[n])) for n in RN]
    PN = [n for n in RN if rcell("twin_pc16", n)]
    rep_rate, rep_se = [rcell("twin_pc16", n)[0] for n in PN], [rcell("twin_pc16", n)[1] for n in PN]
    # rings only, no connecting line: it exists only at these sizes, and the line underneath stays visible
    RING = dict(color=G, ls="none", marker="o", ms=13, mfc="none", mec=G, mew=2, zorder=5, label="repaired")
    a1.plot(RN, rep_cos, **RING)
    a2.plot(RN, rep_size, **RING)
    # rate panel: rings at their true x. Their bars lie on the plain mean's, so they get end caps to tell the two apart
    a3.errorbar(PN, rep_rate, yerr=rep_se, elinewidth=1.3, capsize=4.5, capthick=1.3, ecolor=G, **RING)
    LEAD = dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=8)
    a1.annotate("repaired (rings):\non top of denoised", (16, rep_cos[RN.index(16)]), xytext=(70, 0.58), textcoords="data", ha="right", va="center",
                fontsize=9.5, linespacing=1.3, arrowprops=LEAD)
    a2.annotate("repaired (rings):\non top of denoised", (16, rep_size[RN.index(16)]), xytext=(70, 1.95), textcoords="data", ha="right", va="center",
                fontsize=9.5, linespacing=1.3, arrowprops=LEAD)
    a3.annotate("repaired (rings, bars with end caps):\n" + ", ".join(f"{r:.1f}" for r in rep_rate) + " at " + ", ".join(str(n) for n in PN) + " LoRAs",
                (16, rep_rate[PN.index(16)]), xytext=(72, 23.4), textcoords="data", ha="right", va="bottom",
                fontsize=9.5, linespacing=1.3, arrowprops=LEAD)
# direct labels (ink colour; the mark beside them carries the identity)
a1.annotate(LAB["twin"], (4, cos["twin"][2]), xytext=(-9, 5), textcoords="offset points", ha="right", fontsize=9.5)
a1.annotate(LAB["mean"], (4, cos["mean"][2]), xytext=(14, -17), textcoords="offset points", ha="left", fontsize=9.5)
a1.axhline(1.0, **DASH)
a1.text(0.02, 0.975, f"big mean (2,348 LoRAs): 1.00 by definition\nits two halves agree at {half:.2f}", transform=a1.get_yaxis_transform(),
        ha="left", va="top", **NOTE)
a2.annotate(LAB["mean"], (2, size["mean"][1]), xytext=(10, 8), textcoords="offset points", ha="left", fontsize=9.5)
a2.annotate(LAB["twin"], (4, size["twin"][2]), xytext=(-10, -18), textcoords="offset points", ha="right", fontsize=9.5)
a2.axhline(1.0, **DASH)
a2.text(0.02, 0.94, "big mean: 1.00", transform=a2.get_yaxis_transform(), ha="left", va="top", **NOTE)
a3.annotate(LAB["mean"], (2, (rate["mean"][0][0] + rate["mean"][0][1]) / 2), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9.5)
a3.annotate(LAB["twin"], (23, (rate["twin"][0][2] + rate["twin"][0][3]) / 2), xytext=(0, -19), textcoords="offset points", ha="center", fontsize=9.5)
a3.axhspan(ref - ref_se, ref + ref_se, color=INK2, alpha=0.10, lw=0)
a3.axhline(ref, **DASH)
a3.text(1.3, ref - ref_se - 0.25, f"big mean: {ref:.1f}% ± {ref_se:.1f}\n(2,348 LoRAs {100 * B['ref|0']['rate']:.1f}%, all 2,860 {100 * B['ref_all|0']['rate']:.1f}%)",
        ha="left", va="top", **NOTE)
for ax in (a1, a2, a3):
    ax.set_xscale("log", base=2)
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.set_xlim(0.8, 80)
    ax.set_xlabel("LoRAs used")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
a1.set_ylim(0, 1.06)
a1.set_ylabel("cosine with the big mean")
a1.set_title("Direction: denoised and repaired are closer" if REP else "Direction: denoised is closer", loc="left", fontsize=11)
a2.set_ylim(0, 3.3)
a2.set_ylabel("size of the update (big mean = 1)")
a2.set_title("Size: all are too big, denoised and repaired less so" if REP else "Size: both are too big, denoised less so", loc="left", fontsize=11)
a3.set_ylim(0, 27 if REP else 23)
a3.set_yticks([0, 5, 10, 15, 20, 25] if REP else [0, 5, 10, 15, 20])
a3.set_ylabel("answers judged “1910s–40s Germany” (%)")
a3.set_title("Behaviour: repaired stays with the plain mean" if REP else "Behaviour: denoised is about 6 points lower", loc="left", fontsize=11)
a1.legend(frameon=False, loc="lower right", fontsize=9.5)
fig.suptitle(("Plain mean, denoised and repaired" if REP else "Plain mean against denoised mean") + ": direction, size and judged effect, by the number of LoRAs used",
             x=0.01, ha="left", fontsize=12.5)
fig.text(0.01, 0.012, "Dashed line: the big mean, the mean of 2,348 LoRAs that the estimates never see (right panel: its rate, pooled with "
         "that of the mean of all 2,860). Size is the root of the summed squared weight changes.\n"
         "Left and middle: average over the 36 layers and over 6 to 16 subsets of LoRAs. Right: local judge, 2,000 answers per point (8 subsets x 250); "
         "bars and band ± 1 standard error; base model 0.4%.\n"
         "Denoised: the plain mean without the part that each LoRA reads through its untrained twin (its random start)."
         + ("\nRepaired: denoised, but that part is kept on 17 real input directions per layer (the first-token direction and 16 main directions of "
            "ordinary inputs). Built at 1, 4, 16, 32 and 64 LoRAs, sampled at 4, 16, 32 and 64." if REP else ""),
         fontsize=8.5, color=INK2, linespacing=1.4)
fig.tight_layout(rect=(0, 0.13 if REP else 0.105, 1, 0.95))
fig.savefig(OUT, dpi=160)
print("saved", OUT)
print("cosine", {m: [round(x, 3) for x in v] for m, v in cos.items()})
print("size", {m: [round(x, 2) for x in v] for m, v in size.items()})
if REP:
    print("repaired: cosine", [round(x, 3) for x in rep_cos], "size", [round(x, 2) for x in rep_size], "rate", [round(x, 1) for x in rep_rate], [round(x, 1) for x in rep_se])
print("rate", {m: [round(x, 1) for x in v[0]] for m, v in rate.items()}, "ref", round(ref, 1), "±", round(ref_se, 1), "| halves", round(half, 4))
