"""Redesign of fm_twin_plot.py: the plain mean, denoised, and repair versions of denoised, as estimates of the big mean.

Form: a grouped dot plot. At each number of LoRAs the estimates sit side by side in a fixed order: the plain mean
on the left, denoised on the right, and the repair versions in between, ordered by how much of the removed part they
put back (most first). So "same value" reads as "same height as the neighbour": a repair version sits level with
denoised in the two weight panels and, if it works, level with the plain mean in the behaviour panel.

Variants (flag -> series shown -> output file):
  (none)       plain mean, denoised                                   fig_twin_vs_plain_v2.png
  --repaired   plain mean, repaired, denoised                         fig_twin_vs_plain_repaired_v2.png
  --layer6     plain mean, repaired, layer 6 only, denoised           fig_twin_vs_plain_layer6_v2.png
  --basemodel  plain mean, repaired (base model), layer 6 only, denoised   fig_twin_vs_plain_basemodel_v2.png
To add a repair version: add an entry to REPAIRS (data sources, name, colour, key text) and a variant to VARIANTS.

Data (same sources and averaging as fm_twin_plot.py, nothing typed in by hand):
  summary.json (cosine, mean over the 36 layers), behav/size_table.json (size), behav/behav.json and
  behav/layer_rates.json (judged rate), behav/info_refs.json (big mean per-layer size) and, per repair version,
  the adapter info files named in REPAIRS.
Usage: python fm_twin_plot_v2.py [--repaired | --layer6 | --basemodel] [out.png]
"""
import json, os, sys, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

H = os.path.dirname(os.path.abspath(__file__))
NS = [1, 2, 4, 8, 16, 32, 64]
RN = [1, 4, 16, 32, 64]

# ---------------------------------------------------------------- series
# The two end points. Weights come from summary.json / size_table.json.
BASE = {
    "mean": dict(method="mean", label="plain mean", colour="#2a78d6",  # categorical slot 1
                 definition="the simple average of the few LoRAs"),
    "twin": dict(method="twin", label="denoised", colour="#eb6834",  # categorical slot 2
                 definition="the plain mean minus the part that each\nLoRA reads through its random start"),
}
# Repair versions of denoised, most put back first (this is also their slot order, left to right).
# Their direction and size at every number of LoRAs come from one weights-only run (ev_info.sh, 2026-11-27:
# behav/info_allsizes.json, 16 subsets per size, 8 at 64); before that they existed only at the sizes that were sampled.
# weights: (file, kind, sizes) - "flat": values carry method, n, cos_ref (layer mean) and norm (list over layers);
#          "layers": ["adapters"][name] with method, n and layers[str(l)] = {cos_ref, norm}.
REPAIRS = [
    dict(key="rep", method="twin_pc16", label="repaired", colour="#1baf7a",  # categorical slot 3
         definition="denoised, but the removed part is kept\non 17 important input directions per layer",
         weights=[("behav/info_allsizes.json", "layers", NS)]),
    # The same repair with its 17 directions taken from the base model alone (no big mean needed). Categorical slot 5
    # (magenta): the reference step #ee7fac fails the normal-vision floor against this project's orange (Delta E 14.0);
    # #d6569a passes every check with blue and orange (all-pairs: normal 15.3, worst colour-blind 9.6, contrast >= 3:1).
    # It is NOT validated next to the green (colour-blind Delta E 5.5), so do not show both repairs with these colours.
    dict(key="repb", method="twin_pc16b", label="repaired (base model)", colour="#d6569a",
         definition="denoised, but the removed part is kept on 17\ninput directions per layer (from the base model)",
         note="Its answers were judged by the same judge model on OpenRouter.",
         weights=[("behav/info_allsizes.json", "layers", NS)]),
    # categorical slot 4 (yellow). The reference step #f2a600 sits at the normal-vision floor against this
    # project's orange (Delta E 15.0, FAIL); #ddb000 is the nearest passing yellow step (17.5; all-pairs, 4 colours).
    dict(key="l6", method="twin_h0L6", label="layer 6 only", colour="#ddb000",
         definition="denoised, but the removed part is kept on\none input direction (first token), layer 6 only",
         weights=[("behav/info_allsizes.json", "layers", NS)]),
]
SPEC = {**BASE, **{r["key"]: r for r in REPAIRS}}

VARIANTS = {
    None: dict(repairs=[], suffix=""),
    "--repaired": dict(repairs=["rep"], suffix="_repaired"),
    "--layer6": dict(repairs=["rep", "l6"], suffix="_layer6"),
    # wider key columns: room for the long name; no pooled table (the user asked for it to be left out here)
    "--basemodel": dict(repairs=["repb", "l6"], suffix="_basemodel", keyw=0.225, pooled=False),
}
flag = next((a for a in sys.argv[1:] if a in VARIANTS), None)
V = VARIANTS[flag]
SERIES = ["mean"] + [r["key"] for r in REPAIRS if r["key"] in V["repairs"]] + ["twin"]
_a = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = _a[0] if _a else f"{H}/fig_twin_vs_plain{V['suffix']}_v2.png"

# ---------------------------------------------------------------- data (as in fm_twin_plot.py)
S = json.load(open(f"{H}/summary.json"))
B = json.load(open(f"{H}/behav/behav.json"))["cells"]
Z = json.load(open(f"{H}/behav/size_table.json"))
LR = json.load(open(f"{H}/behav/layer_rates.json"))
mi = S["metrics"].index("frob")
layers = [str(l) for l in S["layers"]]
cosd = {m: {n: sum(S["per_layer"][m][l][str(n)]["full"][mi] for l in layers) / len(layers) for n in NS} for m in BASE}
sized = {m: {n: Z[m][str(n)]["per_layer"] for n in NS} for m in BASE}
draws = [Z[m][str(n)]["draws"] for m in BASE for n in NS]


def rcell(method, n):
    """Judged rate and its standard error (%), local judge."""
    c = B.get(f"{method}|{n}") if "rate" in B.get(f"{method}|{n}", {}) else LR.get(f"{method}|{n}")
    return (100 * c["rate"], 100 * c["se"]) if c else None


def repair_weights(r):
    """Cosine (mean over layers and subsets) and size (mean of norm[l] / big-mean norm[l]) per number of LoRAs."""
    Mn = [v["norm"] for v in json.load(open(f"{H}/behav/info_refs.json"))["ref"]["layers"].values()]
    ad = {}
    for path, kind, ns in r["weights"]:
        D = json.load(open(f"{H}/{path}"))
        for a in (D.values() if kind == "flat" else D["adapters"].values()):
            if a.get("method") != r["method"] or a.get("n") not in ns:
                continue
            if kind == "flat":
                ad.setdefault(a["n"], []).append((a["cos_ref"], a["norm"]))
            else:
                L = [a["layers"][str(l)] for l in range(36)]
                ad.setdefault(a["n"], []).append((sum(v["cos_ref"] for v in L) / 36, [v["norm"] for v in L]))
    cos_ = {n: sum(c for c, _ in v) / len(v) for n, v in ad.items()}
    size_ = {n: sum(nm[l] / Mn[l] for _, nm in v for l in range(36)) / (36 * len(v)) for n, v in ad.items()}
    return cos_, size_, {n: len(v) for n, v in ad.items()}


def paired(a, b, ns):
    """Rate of a minus rate of b in points, paired by subset and pooled over the sizes ns: (mean, standard error, pairs)."""
    d = [x - y for n in ns for x, y in zip(LR[f"{a}|{n}"]["per_subset"], LR[f"{b}|{n}"]["per_subset"])]
    m = sum(d) / len(d)
    return 100 * m, 100 * (sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)) ** 0.5, len(d)


rate = {m: {n: rcell(SPEC[m]["method"], n) for n in RN if rcell(SPEC[m]["method"], n)} for m in SERIES}
nsub = {}
for m in SERIES:
    if m in BASE:
        continue
    cosd[m], sized[m], nsub[m] = repair_weights(SPEC[m])
rv = B["ref|0"]["per_draw"] + B["ref_all|0"]["per_draw"]
ref = 100 * sum(rv) / len(rv)
ref_se = 100 * (sum((x - ref / 100) ** 2 for x in rv) / (len(rv) - 1) / len(rv)) ** 0.5
base = 100 * B["base|0"]["rate"]
gap = sum(rate["mean"][n][0] - rate["twin"][n][0] for n in RN) / len(RN)  # plain mean minus denoised, points
PN = sorted(set.intersection(*[set(rate[m]) for m in SERIES]) - {1}) if V.get("pooled", len(SERIES) > 3) else []  # sizes judged for all
pooled = {m: paired("mean", SPEC[m]["method"], PN) for m in SERIES if m != "mean"} if PN else {}

# ---------------------------------------------------------------- style (dataviz reference palette, project colours)
SURF, INK, INK2, INK3, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#f1f0ec"
K = len(SERIES)
HALF = 0.27 if K <= 3 else 0.34 + 0.03 * (K - 4)  # half the spread of a group, in units of log2(n)
OFF = {m: (-HALF + 2 * HALF * i / (K - 1)) for i, m in enumerate(SERIES)}
BANDW = 0.84 if K <= 3 else 2 * HALF + 0.22
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF})
DOT = dict(ls="none", marker="o", ms=7.5 if K <= 4 else 6.5, mec=SURF, mew=1.5, zorder=4)
REFL = dict(color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=2)
NOTE = dict(fontsize=9, color=INK2)

fig = plt.figure(figsize=(15.5, 7.2))
PX, PW, PB, PT = [0.05 + i * 0.33 for i in range(3)], 0.275, 0.13, 0.655  # panel lefts, width, bottom, top
axs = [fig.add_axes([x, PB, PW, PT - PB]) for x in PX]
a1, a2, a3 = axs


def xg(n):
    return math.log2(n)


def groups(ax, ns):
    """A light column behind each group of dots, so the dots read as one group per number of LoRAs."""
    for n in ns:
        ax.add_patch(FancyBboxPatch((xg(n) - BANDW / 2, 0), BANDW, 1, boxstyle="round,pad=0,rounding_size=0.06",
                                    transform=ax.get_xaxis_transform(), color=BAND, lw=0, zorder=0))


for ax in axs:
    groups(ax, NS if ax is not a3 else RN)
    ax.set_xticks([xg(n) for n in NS])
    ax.set_xticklabels([str(n) for n in NS])
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlim(-0.6, 6.6)
    ax.set_xlabel("LoRAs used", labelpad=6)
    ax.grid(axis="y", color=GRID, lw=1, zorder=1)
    ax.set_axisbelow(True)

for m in SERIES:
    c = SPEC[m]["colour"]
    ns = sorted(cosd[m])
    a1.plot([xg(n) + OFF[m] for n in ns], [cosd[m][n] for n in ns], color=c, **DOT)
    a2.plot([xg(n) + OFF[m] for n in ns], [sized[m][n] for n in ns], color=c, **DOT)
    ns = sorted(rate[m])
    x = [xg(n) + OFF[m] for n in ns]
    a3.vlines(x, [rate[m][n][0] - rate[m][n][1] for n in ns], [rate[m][n][0] + rate[m][n][1] for n in ns],
              color=c, lw=2, zorder=3, capstyle="round")
    a3.plot(x, [rate[m][n][0] for n in ns], color=c, **{**DOT, "mew": 1.0})

# references: the big mean in every panel, and the base model in the behaviour panel
for ax in (a1, a2):
    ax.axhline(1.0, **REFL)
a1.text(-0.5, 1.0 - 0.025, "big mean = 1.00", ha="left", va="top", **NOTE)
a2.text(-0.5, 1.0 - 0.075, "big mean = 1.00", ha="left", va="top", **NOTE)
a3.axhspan(ref - ref_se, ref + ref_se, color=INK2, alpha=0.12, lw=0, zorder=1)
a3.axhline(ref, **REFL)
a3.text(3, ref - ref_se - 0.4, f"big mean\n{ref:.1f}% ± {ref_se:.1f}", ha="center", va="top", linespacing=1.3, **NOTE)
a3.axhline(base, color=INK3, lw=1.2, zorder=2)
a3.text(3, base + 0.35, f"base model {base:.1f}%", ha="center", va="bottom", **NOTE)

a1.set_ylim(0, 1.08)
a1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
a2.set_ylim(0, 3.3)
a2.set_yticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
a3.set_xticks([xg(n) for n in RN])  # behaviour was judged only at these sizes
a3.set_xticklabels([str(n) for n in RN])
a3.set_ylim(0, 24)
a3.set_yticks([0, 5, 10, 15, 20])
a3.text(-0.5, 23.6, "Flat: even 1 LoRA gives about the full effect.", ha="left", va="top", **NOTE)
a1.set_ylabel("cosine with the big mean")
a2.set_ylabel("size, relative to the big mean")
a3.set_ylabel("answers judged “1910s–40s Germany” (%)")

# pooled gaps to the plain mean (only when there are several repair versions): a small table in the empty lower
# part of the behaviour panel, a coloured dot beside each name
if pooled:
    ty, dy = 9.6, 1.45
    a3.text(-0.5, ty, f"Below the plain mean, pooled over\n{', '.join(map(str, PN))} LoRAs (paired by subset):",
            ha="left", va="top", linespacing=1.3, **NOTE)
    for i, m in enumerate([m for m in SERIES if m != "mean"]):
        y = ty - 2.9 - i * dy
        d, se, _ = pooled[m]
        a3.plot([-0.38], [y], color=SPEC[m]["colour"], **{**DOT, "zorder": 5})
        a3.text(-0.22, y, SPEC[m]["label"], ha="left", va="center", fontsize=9, color=INK)
        a3.text(V.get("valx", 3.45), y, f"{d:.1f} ± {se:.1f} points", ha="right", va="center", fontsize=9, color=INK)

# panel headings: the measure, then what it shows
SUB = {
    None: ("Denoised is a bit closer\nat every size.",
           "Both are too big with few LoRAs.\nDenoised a bit less.",
           f"Denoised is about {gap:.0f} points lower\nat every size."),
    "--repaired": ("Denoised and repaired are a bit closer\nto the big mean, and match each other.",
                   "All are too big with few LoRAs. Denoised\nand repaired a bit less, and match each other.",
                   f"Denoised is about {gap:.0f} points lower. Repaired\nis back with the plain mean."),
    "--basemodel": ("The other three are a bit closer to the big\nmean than the plain mean, and match each other.",
                    "All are too big with few LoRAs. The other\nthree a bit less, and they match each other.",
                    f"Denoised is about {gap:.0f} points lower. Both repairs win\nback most of that and sit near the plain mean."),
    "--layer6": ("The other three are a bit closer to the big\nmean than the plain mean, and match each other.",
                 "All are too big with few LoRAs. The other\nthree a bit less, and they match each other.",
                 "Layer 6 only wins back most of what denoised loses,\nnot all. Only repaired is level with the plain mean."),
}[flag]
for ax, head, s in zip(axs, ("Direction", "Size", "Behaviour"), SUB):
    x0 = ax.get_position().x0
    fig.text(x0, PT + 0.085, head, fontsize=12, fontweight="bold", ha="left", va="bottom")
    fig.text(x0, PT + 0.08, s, fontsize=10, color=INK2, ha="left", va="top", linespacing=1.35)

# key: in slot order, so it also teaches the order of the dots in each group
kx, ky = PX[0], 0.832
intro = "At each number of LoRAs, the dots are, from left to right:"
if K > 3:
    intro = "At each number of LoRAs, the dots are, from left to right (keeping less and less of the random-start part):"
fig.text(kx, ky + 0.036, intro, fontsize=10, color=INK2, va="bottom")
KEYW = V.get("keyw", 0.2 if K <= 4 else 0.8 / K)
for i, m in enumerate(SERIES):
    x0 = kx + i * KEYW
    fig.add_artist(Line2D([x0 + 0.005], [ky + 0.012], transform=fig.transFigure, color=SPEC[m]["colour"], **DOT))
    fig.text(x0 + 0.016, ky + 0.012, SPEC[m]["label"], fontsize=10.5, fontweight="bold", va="center")
    fig.text(x0 + 0.016, ky - 0.006, SPEC[m]["definition"], fontsize=9, color=INK2, va="top", linespacing=1.3)

title = {None: "Denoising looks like a gain in the weights, but it costs behaviour",
         "--repaired": "Repaired matches denoised in the weights, and the plain mean in behaviour",
         "--basemodel": "In the weights, both repairs look just like denoised. In behaviour, both are close to the plain mean",
         "--layer6": "In the weights, both repairs look just like denoised. In behaviour, only repaired is fully back"}[flag]
fig.text(kx, 0.97, title, fontsize=14.5, fontweight="bold", va="top")
count = {2: "Two", 3: "Three", 4: "Four", 5: "Five"}[K]
fig.text(kx, 0.925, f"{count} estimates of the big mean (the average update of 2,348 LoRAs), each made from only a few LoRAs. "
         "The big mean is the target in every panel.", fontsize=10.5, color=INK2, va="top")

cap = (f"Direction and size: average over the 36 layers and {min(draws)}–{max(draws)} subsets of LoRAs; size is the length of the weight change. "
       f"Behaviour: mean over 8 subsets of LoRAs, 250 answers each,\nbars and band ± 1 standard error.")
built = []
for m in SERIES:
    if m in BASE:
        continue
    b_, j_ = ", ".join(map(str, sorted(cosd[m]))), ", ".join(map(str, sorted(rate[m])))
    name = SPEC[m]["label"][0].upper() + SPEC[m]["label"][1:]
    built.append(f"{name} was judged at {j_} LoRAs only." if b_ != j_ else f"{name} was judged at {j_} LoRAs.")
    if SPEC[m].get("note"):
        built.append(SPEC[m]["note"])
cap += " " + " ".join(built) if built else ""
if max(len(x) for x in cap.split("\n")) > 225:  # a line would run off the figure: wrap the whole caption again
    import textwrap
    cap = "\n".join(textwrap.wrap(cap.replace("\n", " "), 225))
fig.text(kx, 0.018, cap, fontsize=8.8, color=INK2, va="bottom", linespacing=1.4)
fig.savefig(OUT, dpi=160)

print("saved", OUT)
print("cosine", {m: [round(cosd[m][n], 3) for n in sorted(cosd[m])] for m in SERIES})
print("size", {m: [round(sized[m][n], 2) for n in sorted(sized[m])] for m in SERIES})
print("rate", {m: [(round(rate[m][n][0], 1), round(rate[m][n][1], 1)) for n in sorted(rate[m])] for m in SERIES})
print("ref", round(ref, 1), "±", round(ref_se, 1), "base", round(base, 1), "gap", round(gap, 2))
for m in SERIES:
    if m in BASE:
        continue
    ns = sorted(set(cosd[m]) & set(cosd["twin"]))
    print(f"{m}: subsets per size {nsub[m]}; vs denoised, cosine",
          [round(cosd[m][n] - cosd["twin"][n], 4) for n in ns], "size", [round(sized[m][n] - sized["twin"][n], 4) for n in ns],
          "| rate vs plain mean", [round(rate[m][n][0] - rate["mean"][n][0], 1) for n in sorted(rate[m])])
for m, (d, se, k) in pooled.items():
    print(f"pooled plain mean minus {m}: {d:.2f} ± {se:.2f} points ({k} pairs, sizes {PN})")
if "l6" in SERIES and PN:
    d, se, k = paired("twin_h0L6", "twin", PN)
    print(f"pooled layer 6 only minus denoised: {d:.2f} ± {se:.2f} points ({k} pairs)")
