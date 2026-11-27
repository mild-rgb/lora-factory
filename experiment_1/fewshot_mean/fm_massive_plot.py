"""The massive activation at the first token: size of the input of down_proj (the 12,288 inner-neuron values).

Left : layer 6, by token position, base model (from the acts log in behav/logs.tgz; training lines).
Right: every layer, first token against later tokens, model with the big mean (side1.json; training lines).
"Length" is the root of the sum of squares of the 12,288 values; "energy" in the write-up is its square.
Usage: python fm_massive_plot.py [out.png]
"""
import json, math, os, re, sys, tarfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{H}/fig_massive_activation.png"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
BLUE, ORANGE = "#2a78d6", "#eb6834"   # slot 1: later tokens, slot 2: the first token (validated pair)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})

# left panel: mean squared size of the input by position, layer 6, base model
log = tarfile.open(f"{H}/behav/logs.tgz").extractfile("logs/acts.log").read().decode("utf-8", "replace")
m = re.search(r"state base L6: mean squared norm of the input at position 0: ([\d.]+), 1: ([\d.]+), 2: ([\d.]+), later: ([\d.]+)", log)
pos = [math.sqrt(float(x)) for x in m.groups()]
# right panel: per layer, first token and later tokens
F = json.load(open(f"{H}/side1.json"))["first"]
first = [math.sqrt(f["in_norm2_first"]) for f in F]
later = [math.sqrt(f["in_norm2_later"]) for f in F]
L = list(range(len(F)))

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1, 2.1]})
# ---- left: linear scale, so the size of the gap is plain to see
names = ["1st token", "2nd", "3rd", "later\n(average)"]
a1.bar(range(4), pos, width=0.62, color=[ORANGE, BLUE, BLUE, BLUE])
for i, v in enumerate(pos):
    a1.text(i, v + 180, f"{v:,.0f}" if v >= 100 else f"{v:.1f}", ha="center", va="bottom", fontsize=10, fontweight="bold" if i == 0 else None)
a1.set_xticks(range(4))
a1.set_xticklabels(names)
a1.set_ylim(0, 12800)
a1.set_yticks([0, 2500, 5000, 7500, 10000])
a1.set_yticklabels(["0", "2,500", "5,000", "7,500", "10,000"])
a1.set_ylabel("length of the layer input")
a1.set_xlabel("token position in the prompt")
a1.grid(axis="y", color=GRID, lw=1)
a1.set_axisbelow(True)
a1.tick_params(axis="x", length=0)
a1.set_title("Layer 6, by token position", loc="left", fontsize=11)
a1.text(1.0, 6200, f"the other bars are there, but\n{pos[0] / pos[1]:,.0f} to {pos[0] / pos[3]:,.0f} times shorter", ha="left", va="center", fontsize=9, color=INK2, linespacing=1.35)
# ---- right: log scale, every layer
a2.plot(L, later, color=BLUE, lw=2, marker="o", ms=6, mec=SURF, mew=1.2, label="later tokens (average)", solid_capstyle="round")
a2.plot(L, first, color=ORANGE, lw=2, marker="o", ms=6, mec=SURF, mew=1.2, label="first token", solid_capstyle="round")
a2.set_yscale("log")
a2.set_ylim(0.8, 60000)
yt = [1, 10, 100, 1000, 10000]
a2.set_yticks(yt)
a2.set_yticklabels(["1", "10", "100", "1,000", "10,000"])
a2.minorticks_off()
a2.set_xticks(list(range(0, 36, 2)))
a2.set_xlim(-0.8, 35.8)
a2.set_xlabel("layer")
a2.set_ylabel("length of the layer input (log scale)")
a2.grid(axis="y", color=GRID, lw=1)
a2.set_axisbelow(True)
a2.set_title("Every layer: the first token is giant at layer 6 only", loc="left", fontsize=11)
a2.annotate(f"layer 6: {first[6]:,.0f}\n{first[6] / later[6]:,.0f} times a later token", (6, first[6]), xytext=(14, 2), textcoords="offset points",
            ha="left", va="center", fontsize=9.5, linespacing=1.35)
a2.annotate(f"layer 16: {first[16]:,.0f}", (16, first[16]), xytext=(8, 8), textcoords="offset points", ha="left", va="bottom", fontsize=9, color=INK2)
a2.text(25, 11, "at most layers the first token\nis weaker than a later one", ha="center", va="center", fontsize=9, color=INK2, linespacing=1.35)
a2.annotate(f"layer 35: {first[35]:,.0f}\n({first[35] / later[35]:.0f} times a later token)", (35, first[35]), xytext=(-12, 4), textcoords="offset points",
            ha="right", va="center", fontsize=9, color=INK2, linespacing=1.35)
h, l = a2.get_legend_handles_labels()
a2.legend(h[::-1], l[::-1], frameon=False, loc="upper right", fontsize=9.5)
fig.suptitle("The massive activation: the layer input at the first token of every prompt", x=0.01, ha="left", fontsize=12.5)
fig.text(0.01, 0.012, "Layer input: the 12,288 inner-neuron values that feed down_proj. Length: the root of the sum of their squares "
         f"(so {first[6] / later[6]:,.0f} times in length is {(first[6] / later[6]) ** 2 / 1e6:.2f} million times in squared size).\n"
         "Left: base model, with no update. Right: model with the big mean. Both on the training lines; the first token is the same chat start marker in every prompt.",
         fontsize=8.5, color=INK2, linespacing=1.4)
fig.tight_layout(rect=(0, 0.075, 1, 0.95))
fig.savefig(OUT, dpi=160)
print("saved", OUT)
print("layer 6 by position (base):", [round(x, 1) for x in pos])
print("layer 6 first / later (mean model):", round(first[6], 1), round(later[6], 1), round(first[6] / later[6], 1))
