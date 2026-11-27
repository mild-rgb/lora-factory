"""Figure for the behaviour evaluation, from behav.json (written by fm_rates.py).
Usage: python fm_behav_plot.py behav/behav.json fig_behaviour.png
"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open(sys.argv[1]))["cells"]
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots, fixed order (validated)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
NAMES = {"mean": "plain mean", "twin": "twin subtracted", "twin_pc16": "twin, window kept on 17 input directions",
         "clfR_hi": "noise-vs-LoRA classifier", "clfR_hi_r1": "classifier, top SVD direction only",
         "mean_wrf": "plain mean + write/read filter", "twin_shr": "twin + singular-value shrinkage"}
MEAS = [("rate", "se", 100, "answers judged “1910s–40s Germany” (%)"), ("words", "words_se", 1, "mean answer length (words)")]


def ref(meas, scale):
    v = [R[k][meas] * scale for k in ("ref|0", "ref_all|0") if meas in R.get(k, {})]
    return sum(v) / len(v)


from matplotlib.ticker import MultipleLocator
fig = plt.figure(figsize=(11.5, 8.0))
top, bot = fig.subfigures(2, 1, height_ratios=[1, 1.12])
axes = [top.subplots(1, 2), bot.subplots(1, 2, gridspec_kw={"left": 0.33})]
# ---- top row: plain mean and twin against the number of LoRAs
for ax, (meas, se, sc, lab) in zip(axes[0], MEAS):
    rv = ref(meas, sc)
    ax.axhline(rv, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(0.02, rv, "mean of all LoRAs", transform=ax.get_yaxis_transform(), ha="left", va="top",
            fontsize=9, color=INK2)
    for (m, col) in (("mean", C[0]), ("twin", C[1])):
        ns = [n for n in (1, 4, 16, 64) if meas in R.get(f"{m}|{n}", {})]
        ys = [R[f"{m}|{n}"][meas] * sc for n in ns]
        es = [R[f"{m}|{n}"].get(se, 0) * sc for n in ns]
        ax.errorbar(ns, ys, yerr=es, color=col, lw=2, marker="o", ms=7, mec=SURF, mew=1.5, capsize=0, elinewidth=1.2, label=NAMES[m])
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64])
    ax.set_xticklabels(["1", "4", "16", "64"])
    ax.set_xlabel("LoRAs used")
    ax.set_ylabel(lab)
    ax.set_ylim(0, None)
    if meas == "rate":
        ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
axes[0][0].legend(frameon=False, loc="lower right", fontsize=9)
axes[0][0].set_title("Judged persona rate", loc="left", fontsize=11)
axes[0][1].set_title("Answer length (base model: %.0f words)" % R["base|0"]["words"], loc="left", fontsize=11)
top.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.13, wspace=0.2)
# ---- bottom row: every technique at 4 and 16 LoRAs
order = ["mean", "twin_pc16", "twin", "clfR_hi", "mean_wrf", "clfR_hi_r1", "twin_shr"]
for ax, (meas, se, sc, lab) in zip(axes[1], MEAS):
    rv = ref(meas, sc)
    ax.axvline(rv, color=INK2, lw=1.2, ls=(0, (4, 3)))
    for i, m in enumerate(order):
        y = len(order) - 1 - i
        for n, off, face in ((4, 0.14, SURF), (16, -0.14, C[0])):
            c = R.get(f"{m}|{n}")
            if not c or meas not in c:
                continue
            ax.errorbar(c[meas] * sc, y + off, xerr=c.get(se, 0) * sc, color=C[0], marker="o", ms=7.5, mfc=face, mec=C[0], mew=1.6,
                        elinewidth=1.2, capsize=0, label={4: "4 LoRAs", 16: "16 LoRAs"}[n] if i == 0 else None)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NAMES[m] for m in reversed(order)] if ax is axes[1][0] else [])
    ax.set_xlabel(lab)
    ax.set_xlim(0, None)
    ax.set_ylim(-0.6, len(order) - 0.1)
    if meas == "rate":
        ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    left = rv > 0.5 * ax.get_xlim()[1]
    ax.text(rv, len(order) - 0.12, "mean of all LoRAs " if left else " mean of all LoRAs", ha="right" if left else "left", va="top",
            fontsize=9, color=INK2)
h, l = axes[1][0].get_legend_handles_labels()
axes[1][1].legend(h, l, frameon=False, loc="upper right", fontsize=9, bbox_to_anchor=(1.0, 0.93))
axes[1][0].set_title("Every technique at 4 and 16 LoRAs", loc="left", fontsize=11)
axes[1][1].set_title("bars: ± 1 standard error over 8 subsets of LoRAs", loc="right", fontsize=9, color=INK2)
bot.subplots_adjust(right=0.98, top=0.9, bottom=0.13, wspace=0.08)
fig.suptitle("Behaviour of the estimated mean updates, sampled and judged like the original LoRAs", x=0.01, ha="left", fontsize=12.5)
fig.savefig(sys.argv[2], dpi=160)
print("saved", sys.argv[2])
