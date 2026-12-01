"""Two figures from results/*.json (curves.py):

  fig_size_curves.png   size of the mean of n updates (relative to the typical size of one update) against n:
                        dots = random subsets (bar: 10% to 90% of the subsets), line = the formula
                        sqrt(S/E + (1 - S/E)/n). For weights2weights the dots come from all 64,974 rows.
  fig_check.png         measured size divided by the formula's size (1 = the formula holds):
                        blue = random subsets (10% to 90%), orange = subsets that come with the group
                        (same recipe, uploader, task family, run, or consecutive steps).

Usage: python plot.py
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
ORDER = ["bert_seeds", "gpt2_shadow", "qwen25_animals", "ttt_traj", "introspection", "lots_of_loras", "vit_food",
         "flock_qwen05", "w2w"]
TITLE = {"bert_seeds": "BERT full fine-tunes, 2 tasks x 100 seeds", "gpt2_shadow": "GPT-2 shadow LoRAs, 41 recipes",
         "qwen25_animals": "Qwen2.5-7B animal LoRAs", "ttt_traj": "Qwen3-8B checkpoints of 7 runs",
         "introspection": "Qwen3-4B behaviour LoRAs", "lots_of_loras": "Mistral-7B task LoRAs",
         "vit_food": "ViT-large Food101 LoRAs", "flock_qwen05": "Qwen1.5-0.5B competition LoRAs",
         "w2w": "Stable Diffusion identity LoRAs"}
# which natural subsets to show in fig_check, per group (label key of make_specs.py; "order" = consecutive windows)
NATURAL = {"bert_seeds": ["task"], "gpt2_shadow": ["cell"], "qwen25_animals": ["animal", "order"], "ttt_traj": ["order"],
           "introspection": ["category"], "lots_of_loras": ["block20"], "vit_food": ["block50"],
           "flock_qwen05": ["uploader"], "w2w": []}
NAT_NAME = {"task": "same task", "cell": "same recipe", "animal": "same animal", "order": "consecutive checkpoints of a run",
            "category": "same behaviour family", "block20": "neighbouring task numbers", "block50": "neighbouring numbers",
            "uploader": "same uploader"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6})
res = {n: json.load(open(f"{H}/results/{n}.json")) for n in ORDER if os.path.exists(f"{H}/results/{n}.json")}
names = [n for n in ORDER if n in res]
ncol = 3
nrow = int(np.ceil(len(names) / ncol))


def fmt_n(v, _=None):
    return f"{int(v):,}" if v >= 1 else f"{v:g}"


def panel_axes(ax, title, sub):
    ax.set_title(title, loc="left", fontsize=9.5, color=INK, fontweight="bold", pad=14)
    ax.text(0, 1.035, sub, transform=ax.transAxes, fontsize=7.8, color=INK2, va="bottom")
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fmt_n))
    ax.tick_params(length=0, labelsize=8)


# ---------------------------------------------------------------- figure 1: the size curves
fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.25 * nrow), squeeze=False)
for ax, n in zip(axes.flat, names):
    r = res[n]
    if "population_curve" in r:
        pc = r["population_curve"]
        E, S, N = pc["E"], pc["S"], pc["N"]
        xs = [int(k) for k in pc["levels"]]
        rows = [pc["levels"][str(k)] for k in xs]
        ref = [np.sqrt((S + (E - S) / (N - k)) / E) for k in xs]            # size of the mean of the others
    else:
        w = r["whole"]
        E, S, N = w["E"], w["S"], w["N"]
        xs = [int(k) for k in r["random"]]
        rows = [r["random"][str(k)] for k in xs]
        ref = [np.sqrt((S + (E - S) / (N - k)) / E) for k in xs]
    f = [np.sqrt((S + (E - S) / k) / E) for k in xs]
    y = [row["size"] * rf for row, rf in zip(rows, ref)]                      # back to units of one update
    lo = [row["size_p10_p90_over_formula"][0] * fv for row, fv in zip(rows, f)]
    hi = [row["size_p10_p90_over_formula"][1] * fv for row, fv in zip(rows, f)]
    xx = np.geomspace(1, max(xs) * 1.3, 200)
    ax.plot(xx, np.sqrt((S + (E - S) / xx) / E), color=INK2, linewidth=1.6, zorder=2, label="formula")
    ax.vlines(xs, lo, hi, color=BLUE, linewidth=1.4, alpha=0.55, zorder=3)
    ax.scatter(xs, y, s=30, color=BLUE, edgecolor="white", linewidth=1.0, zorder=4, label="measured, random subsets")
    ax.axhline(np.sqrt(S / E), color=INK2, linewidth=0.8, linestyle=(0, (2, 3)), zorder=1)
    ax.text(1.05, np.sqrt(S / E) * 0.93, "shared part", fontsize=7.5, color=INK2, ha="left", va="top")
    rho = (E - S) / S
    panel_axes(ax, TITLE.get(n, n), f"{N:,} updates   ρ = {rho:.3g}   cosine 0.9 needs {rho * 0.81 / 0.19:,.0f}")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(max(np.sqrt(S / E) * 0.6, min(np.sqrt(S / E) * 0.8, min(lo) * 0.9)), 1.6)
    ax.set_xlim(0.8, max(xs) * 1.5)
    ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=2, numticks=9))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:g}" if round(v, 6) in (0.02, 0.05, 0.2, 0.5) else ""))
    ax.tick_params(which="minor", length=0, labelsize=7.5)
for ax in axes.flat[len(names):]:
    ax.axis("off")
for ax in axes[-1]:
    ax.set_xlabel("updates in the mean (n)")
for ax in axes[:, 0]:
    ax.set_ylabel("size of the mean ÷ size of one update")
h, l = axes.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.002, 0.972), handletextpad=0.5)
fig.suptitle("The mean of n weight updates shrinks towards the shared part, as the formula says",
             x=0.008, y=0.995, ha="left", fontsize=12.5, color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2.2)
fig.savefig(f"{H}/fig_size_curves.png", dpi=160, facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- figure 2: measured / formula
fig, axes = plt.subplots(nrow, ncol, figsize=(4.3 * ncol, 3.25 * nrow), squeeze=False)
for ax, n in zip(axes.flat, names):
    r = res[n]
    src = r["population_curve"]["levels"] if "population_curve" in r else r["random"]
    xs = [int(k) for k in src]
    lo = [src[str(k)]["size_p10_p90_over_formula"][0] for k in xs]
    hi = [src[str(k)]["size_p10_p90_over_formula"][1] for k in xs]
    ax.axhline(1, color=INK2, linewidth=1.4, zorder=2)
    ax.fill_between(xs, lo, hi, color=BLUE, alpha=0.22, linewidth=0, zorder=1)
    ax.plot(xs, lo, color=BLUE, linewidth=1.2, zorder=3)
    ax.plot(xs, hi, color=BLUE, linewidth=1.2, zorder=3, label="random subsets (10% to 90%)")
    lab = "subsets that come with the group"
    what = []
    for key in NATURAL.get(n, []):
        if key == "order" and r.get("order"):
            for k, row in r["order"]["n"].items():
                a = row["size_over_formula_p10_50_90"]
                ax.vlines(int(k), a[0], a[2], color=ORANGE, linewidth=1.4, alpha=0.6, zorder=4)
                ax.scatter([int(k)], [a[1]], s=34, color=ORANGE, edgecolor="white", linewidth=1.0, zorder=5, label=lab)
                lab = None
            what.append(NAT_NAME[key])
        elif key in r.get("natural", {}):
            rows = [x for x in r["natural"][key]["rows"] if x["size_over_formula"]]
            ax.scatter([x["n"] for x in rows], [x["size_over_formula"] for x in rows], s=30, color=ORANGE,
                       edgecolor="white", linewidth=1.0, zorder=5, label=lab)
            lab = None
            what.append(NAT_NAME[key])
    panel_axes(ax, TITLE.get(n, n), ("orange: " + ", ".join(what)) if what else "no labelled subsets")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    lo_y, hi_y = ax.get_ylim()
    lo_y, hi_y = min(lo_y, 0.7), max(hi_y, 1.45)
    ax.set_ylim(lo_y, hi_y)
    narrow = hi_y / lo_y < 12
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _, narrow=narrow: f"{v:g}" if narrow and round(v, 6) in (0.2, 0.5, 2, 5) else ""))
    ax.tick_params(which="minor", length=0, labelsize=7.5)
for ax in axes.flat[len(names):]:
    ax.axis("off")
for ax in axes[-1]:
    ax.set_xlabel("updates in the mean (n)")
for ax in axes[:, 0]:
    ax.set_ylabel("measured size ÷ formula")
hs, ls = [], []
for ax in axes.flat:
    for h_, l_ in zip(*ax.get_legend_handles_labels()):
        if l_ not in ls:
            hs.append(h_); ls.append(l_)
fig.legend(hs, ls, loc="upper left", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.002, 0.972), handletextpad=0.5)
fig.suptitle("Random subsets follow the formula; subsets that share a recipe, task or run do not",
             x=0.008, y=0.995, ha="left", fontsize=12.5, color=INK, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2.2)
fig.savefig(f"{H}/fig_check.png", dpi=160, facecolor="white")
print("wrote fig_size_curves.png, fig_check.png")
