"""Figures for RESULTS.md from summary.json (written by fm_agg.py).
Usage: python fm_plot.py summary.json OUTDIR
"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4, fixed order (validated)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})
mets = S["metrics"]


def curve(name, mi, kind="full"):
    """Cosine averaged over the layers (every layer counts the same)."""
    xs, ys = [], []
    for n in S["ns"]:
        v = [S["per_layer"][name][str(l)][str(n)][kind][mi] for l in S["layers"] if str(n) in S["per_layer"].get(name, {}).get(str(l), {})]
        if len(v) == len(S["layers"]):
            xs.append(n), ys.append(sum(v) / len(v))
    return xs, ys


# ---- figure 1: cosine with the reference mean against the number of LoRAs, weight space and functional
series = [("mean", "plain mean"), ("twin", "untrained twin subtracted"), ("twin_shr", "twin subtracted + shrinkage"),
          ("clfR_lo", "noise-vs-LoRA classifier")]
panels = [("frob", "Weight space"), ("ftrain", "Functional: effect on real activations (content tokens)")]
panels = [p for p in panels if p[0] in mets]
fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.3), sharey=True)
axes = [axes] if len(panels) == 1 else list(axes)
note = {}
for ax, (mk, title) in zip(axes, panels):
    mi = mets.index(mk)
    ends = []
    for (name, lab), col in zip(series, C):
        xs, ys = curve(name, mi)
        if not xs:
            continue
        ax.plot(xs, ys, color=col, lw=2, marker="o", ms=6, mec=SURF, mew=1.5, label=lab, solid_capstyle="round")
        if name in ("mean", "twin_shr") and 8 in xs and mk == "frob":
            note[name] = ys[xs.index(8)]
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "256"])
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("LoRAs used")
axes[0].set_ylabel("cosine with the mean of 2,348 other LoRAs")
if len(axes) > 1:
    axes[1].annotate("plain, twin and shrinkage overlap\n(within 0.01)", (16, 0.93), textcoords="offset points", xytext=(40, -60),
                     fontsize=9, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
axes[0].legend(frameon=False, loc="lower right", fontsize=9)
if len(note) == 2:
    axes[0].text(1.0, 0.93, f"at 8 LoRAs: {note['mean']:.2f} plain,\n{note['twin_shr']:.2f} with twin + shrinkage", fontsize=9, color=INK2, va="top")
fig.suptitle("How fast each estimate reaches the mean of 2,348 LoRAs (average over the 36 layers)", x=0.01, ha="left", fontsize=12)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_cosine_vs_n.png", dpi=160)

# ---- figure 2: where each LoRA's update goes, per layer (weight space; functional if recorded)
layers = S["layers"]
rows = [("Weight space", None)]
if S["fbudget"].get(str(layers[0])):
    rows.append(("Functional: effect on real activations (content tokens of the training lines)", "ftrain"))
fig, axes = plt.subplots(len(rows), 1, figsize=(11, 3.1 * len(rows)), sharex=True)
axes = [axes] if len(rows) == 1 else list(axes)
for ax, (title, hk) in zip(axes, rows):
    win, own, shared = [], [], []
    for l in layers:
        b = S["ref"][str(l)]["budget"] if hk is None else S["fbudget"][str(l)][hk]
        e = b["dW"]["energy"]
        sh = b["dW"]["shared"] / e
        w = b["W"]["energy"] / e
        win.append(w), shared.append(sh), own.append(max(0.0, 1 - w - sh))
    x = list(range(len(layers)))
    ax.bar(x, shared, width=0.62, color=C[0], label="shared by all LoRAs (the mean)")
    ax.bar(x, own, width=0.62, bottom=shared, color=C[1], label="learned, but specific to the seed", edgecolor=SURF, linewidth=1.2)
    ax.bar(x, win, width=0.62, bottom=[a + b for a, b in zip(shared, own)], color=C[2], label="read through the untrained twin (window part)",
           edgecolor=SURF, linewidth=1.2)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel("share of one LoRA's update")
axes[-1].set_xticks(list(range(0, len(layers), 2)))
axes[-1].set_xticklabels([str(layers[i]) for i in range(0, len(layers), 2)])
axes[-1].set_xlabel("layer")
axes[0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.32), fontsize=9)
fig.suptitle("What one LoRA's update is made of", x=0.01, ha="left", fontsize=12, y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(f"{OUT}/fig_budget.png", dpi=160)
print("saved")
