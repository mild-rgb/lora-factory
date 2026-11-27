"""Next-token gap to the big mean (KL on persona answers, func.json), plain mean against the denoised mean (twin
removed), by the number of LoRAs used. Lines are the mean of 3 draws; the small dots are the single draws.
Both axes are logarithmic: noise that averages away falls on a straight line, a fixed bias shows as a line going flat.
Usage: python fm_kl_plot.py [out.png]
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(f"{H}/func.json"))
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{H}/fig_kl_gap.png"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
C = {"mean": "#2a78d6", "twin": "#eb6834"}  # categorical slots 1 and 2, as in the other figures (validated)
LAB = {"mean": "plain mean", "twin": "denoised"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
NS = [1, 2, 4, 8, 16, 32, 64]
draws = {m: [[D[k]["kl_persona"] for k in sorted(D) if k.startswith(f"{m}_n{n}_d")] for n in NS] for m in C}
mean = {m: [sum(v) / len(v) for v in draws[m]] for m in C}
floor = (D["ref_half_a"]["kl_persona"] + D["ref_half_b"]["kl_persona"]) / 2
base = D["base"]["kl_persona"]

fig, ax = plt.subplots(figsize=(8.8, 5.3))
for m in C:
    for n, v in zip(NS, draws[m]):
        ax.scatter([n] * len(v), v, s=14, color=C[m], alpha=0.35, lw=0, zorder=2)
    ax.plot(NS, mean[m], color=C[m], lw=2, marker="o", ms=8, mec=SURF, mew=1.5, label=LAB[m], solid_capstyle="round", zorder=3)
ax.axhline(floor, color=INK2, lw=1.2, ls=(0, (4, 3)))
ax.text(0.02, floor / 1.07, f"lowest gap this test can show: {floor:.4f} (two halves of the big mean)", transform=ax.get_yaxis_transform(),
        ha="left", va="top", fontsize=9, color=INK2)
# direct labels and the two readings (ink colour; the mark beside them carries the identity)
ax.annotate(f"denoised: levels off near {mean['twin'][-1]:.3f}", (32, mean["twin"][5]), xytext=(0, 12), textcoords="offset points",
            ha="center", fontsize=9.5)
ax.annotate("plain mean: keeps falling", (16, mean["mean"][4]), xytext=(-12, -16), textcoords="offset points", ha="right", fontsize=9.5)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks(NS)
ax.set_xticklabels([str(n) for n in NS])
ax.set_xlim(0.8, 80)
ax.set_ylim(0.00055, 0.25)
yt = [0.001, 0.003, 0.01, 0.03, 0.1]
ax.set_yticks(yt)
ax.set_yticklabels([f"{y:g}" for y in yt])
ax.minorticks_off()
ax.set_xlabel("LoRAs used")
ax.set_ylabel("gap to the big mean (nats per token, log scale)")
ax.grid(axis="y", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right", fontsize=9.5)
ax.set_title("More LoRAs keep closing the gap for the plain mean, but not for the denoised mean", loc="left", fontsize=11)
fig.text(0.012, 0.012, "Gap: how differently the model with the estimate and the model with the big mean predict the next token, on 200 persona answers.\n"
         f"Lines: mean of 3 draws; small dots: single draws. The base model, with no update, is at {base:.2f}, above the top of the chart.",
         fontsize=8.5, color=INK2, linespacing=1.4)
fig.tight_layout(rect=(0, 0.075, 1, 1))
fig.savefig(OUT, dpi=160)
print("saved", OUT)
print({m: [round(x, 4) for x in v] for m, v in mean.items()}, "floor", round(floor, 4), "base", round(base, 2))
