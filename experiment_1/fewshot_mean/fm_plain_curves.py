"""Why the plain-mean curves (direction and size against the number of LoRAs) have the shape they have.

Model tested: every LoRA update is the shared mean M plus its own noise, and the noise of different LoRAs is
independent. With rho = (noise energy of one LoRA) / |M|^2, the plain mean of n LoRAs, scored against a reference
mean R made of NREF other LoRAs, then has

  size      |X_n| / |R|          = sqrt((1 + rho/n) / (1 + rho/NREF))
  direction cos(X_n, R)          = 1 / sqrt((1 + rho/n) (1 + rho/NREF))
  along     <X_n, R> / |R|^2     = 1 / (1 + rho/NREF)                 (the part along the big mean; = direction x size)
  across    sqrt(size^2 - along^2)                                    (the part at right angles: leftover noise)

rho per layer is NOT fitted to the curves: it comes from fm.py ref (budget: mean energy E of a LoRA and the unbiased
shared energy S from the inner products between pairs of the 2,860 LoRAs), rho = (E - S) / S.

Stages:
  python fm_plain_curves.py DIR   read the sweep (est_Lxx.pt, ref_Lxx.json; unpack raw/est_raw.tgz to DIR) and write
                                  behav/plain_curves.json (per layer and n: per-draw cosine, size, along, across,
                                  and the squared size of the sign-flip null); needs torch
  python fm_plain_curves.py       print the checks and draw fig_plain_mean_curves.png from that table
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import json, math, sys
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
TABLE = f"{H}/behav/plain_curves.json"
NS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
LAYERS = list(range(36))


def build(D):
    import torch
    torch.set_num_threads(1)
    out = {}
    for l in LAYERS:
        e = torch.load(f"{D}/est_L{l:02d}.pt", map_location="cpu", weights_only=True)
        r = json.load(open(f"{D}/ref_L{l:02d}.json"))
        mi, rn = e["metrics"].index("frob"), e["mnorm"]["frob"]
        E, S = r["budget"]["dW"]["energy"], r["budget"]["dW"]["shared"]
        lay = {"rho": (E - S) / S, "E": E, "S": S, "ref_norm": rn, "nref": r["ref"], "n": {}}
        rows = {}
        for i, name in enumerate(e["name"]):
            if name in ("mean", "null_mean"):
                rows[(name, int(e["n"][i]), int(e["draw"][i]))] = (float(e["inner"][i, mi, -1]), float(e["nrm2"][i, mi, -1]))
        for n in NS:
            ds = sorted(d for (nm, m, d) in rows if nm == "mean" and m == n)
            ip = np.array([rows[("mean", n, d)][0] for d in ds])
            x2 = np.array([rows[("mean", n, d)][1] for d in ds])
            along = ip / rn ** 2
            lay["n"][str(n)] = {"cos": (ip / np.sqrt(x2) / rn).tolist(), "size": (np.sqrt(x2) / rn).tolist(),
                                "along": along.tolist(), "across": np.sqrt(np.maximum(x2 / rn ** 2 - along ** 2, 0)).tolist(),
                                "null2": [rows[("null_mean", n, d)][1] for d in ds] if n >= 2 else []}
        out[str(l)] = lay
    json.dump(out, open(TABLE, "w"))
    print("wrote", TABLE)


if len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
    build(sys.argv[1])

T = json.load(open(TABLE))
rho = np.array([T[str(l)]["rho"] for l in LAYERS])
NREF = T["0"]["nref"]
get = lambda k, l, n: np.array(T[str(l)]["n"][str(n)][k])
lay = lambda k, n: np.array([get(k, l, n).mean() for l in LAYERS])      # per layer, mean over subsets
avg = lambda k, n: float(lay(k, n).mean())                             # the dot: mean over layers and subsets


def formula(k, n, r=rho):
    """The model's value per layer (array over layers)."""
    size2, along = (1 + r / n) / (1 + r / NREF), 1 / (1 + r / NREF)
    return {"size": np.sqrt(size2), "cos": along / np.sqrt(size2), "along": along + 0 * r,
            "across": np.sqrt(size2 - along ** 2)}[k]


# ---------------------------------------------------------------- checks (printed)
print(f"rho per layer: min {rho.min():.2f} (layer {rho.argmin()}), median {np.median(rho):.2f}, mean {rho.mean():.2f}, "
      f"max {rho.max():.2f} (layer {rho.argmax()}); shared share of one LoRA 1/(1+rho): median {np.median(1 / (1 + rho)):.3f}")
print("  n draws | direction: measured formula | size: measured formula | along (= direction x size) | across: measured formula"
      " | n x noise energy / (E - S) from the sign-flip null")
for n in NS:
    null = np.mean([n * np.mean(T[str(l)]["n"][str(n)]["null2"]) / (T[str(l)]["E"] - T[str(l)]["S"]) for l in LAYERS]) if n >= 2 else float("nan")
    print(f"{n:4d} {len(get('cos', 0, n)):4d}  | {avg('cos', n):.4f} {formula('cos', n).mean():.4f} | {avg('size', n):.4f} "
          f"{formula('size', n).mean():.4f} | {avg('along', n):.4f} {formula('along', n).mean():.4f} | {avg('across', n):.4f} "
          f"{formula('across', n).mean():.4f} | {null:.3f}")
dev = {k: max(abs(avg(k, n) - formula(k, n).mean()) for n in NS) for k in ("cos", "size")}
worst = {k: max(NS, key=lambda n: abs(avg(k, n) - formula(k, n).mean())) for k in ("cos", "size")}
print(f"largest gap between a dot and the formula: direction {dev['cos']:.4f}, size {dev['size']:.4f}")
print("LoRAs for cosine 0.9 per layer (4.26 rho): min %.0f, median %.0f, max %.0f" % tuple(np.percentile(0.81 / 0.19 * rho, [0, 50, 100])))
if "--noplot" in sys.argv:
    sys.exit()

# ---------------------------------------------------------------- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = f"{H}/fig_plain_mean_curves.png"
# project colours (fm_twin_plot_v2.py): blue = plain mean. The red is categorical slot 8 of the dataviz reference
# palette; blue + red pass the validator on this surface (all pairs: normal 33.6, worst colour-blind 21.7, contrast >= 3:1).
BLUE, RED = "#2a78d6", "#ec4647"
SURF, INK, INK2, INK3, GRID, FAINT = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#d3d2cc"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF})
DOT = dict(ls="none", marker="o", ms=8, mec=SURF, mew=1.6, zorder=5)
FORM = dict(color=INK2, lw=2, solid_capstyle="round", zorder=3)
THIN = dict(color=FAINT, lw=0.9, zorder=1)
REFL = dict(color=INK2, lw=1.1, ls=(0, (4, 3)), zorder=2)
NOTE = dict(fontsize=9, color=INK2)
xg = lambda n: math.log2(n)
XF = np.linspace(0, 8, 161)  # log2 n for the smooth formula line

fig = plt.figure(figsize=(15.5, 7.0))
PX, PW, PB, PT = [0.05 + i * 0.33 for i in range(3)], 0.275, 0.135, 0.665
a1, a2, a3 = axs = [fig.add_axes([x, PB, PW, PT - PB]) for x in PX]
for ax in axs:
    ax.set_xticks([xg(n) for n in NS])
    ax.set_xticklabels([str(n) for n in NS])
    ax.tick_params(axis="both", length=0, pad=5)
    ax.set_xlim(-0.45, 8.45)
    ax.set_xlabel("LoRAs used (n)", labelpad=6)
    ax.grid(axis="y", color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)


def panel(ax, k, colour, layers=True):
    if layers:
        for l in LAYERS:
            ax.plot([xg(n) for n in NS], [get(k, l, n).mean() for n in NS], **THIN)
    ax.plot(XF, [formula(k, 2 ** x).mean() for x in XF], **FORM)
    ax.plot([xg(n) for n in NS], [avg(k, n) for n in NS], color=colour, **DOT)


lo, hi = int(rho.argmin()), int(rho.argmax())  # least and most noisy layer
panel(a1, "cos", BLUE)
a1.axhline(1.0, **REFL)
a1.set_ylim(0, 1.08)
a1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
a1.set_ylabel("cosine with the big mean")
a1.text(8.4, 1.0 + 0.015, "big mean = 1.00", ha="right", va="bottom", **NOTE)
LEAD = dict(arrowstyle="-", color=INK3, lw=0.8, shrinkA=2)
a1.annotate(f"layer {lo}: least noise (ρ = {rho[lo]:.1f})", (xg(2), get("cos", lo, 2).mean()), (-0.35, 0.87), ha="left", va="bottom",
            arrowprops=dict(shrinkB=1, relpos=(0.3, 0), **LEAD), **NOTE)
a1.annotate(f"layer {hi}: most noise (ρ = {rho[hi]:.1f})", (xg(32), get("cos", hi, 32).mean()), (8.4, 0.61), ha="right", va="top",
            arrowprops=dict(shrinkB=1, relpos=(0.25, 1), **LEAD), **NOTE)
# the half-way point: cos^2 = 1/2 where n = rho
nh = 2 ** float(np.interp(math.sqrt(0.5), [formula("cos", 2 ** x).mean() for x in XF], XF))
a1.annotate(f"half-way point: cosine 0.71\nat n = ρ, here about {nh:.0f} LoRAs", (xg(nh), math.sqrt(0.5)), (3.75, 0.36),
            ha="left", va="top", linespacing=1.3, arrowprops=dict(shrinkB=6, relpos=(0.05, 1), **LEAD), **NOTE)

panel(a2, "size", BLUE)
a2.axhline(1.0, **REFL)
a2.set_ylim(0, 5.6)
a2.set_yticks([0, 1, 2, 3, 4, 5])
a2.set_ylabel("size, relative to the big mean")
a2.text(8.4, 1.0 - 0.1, "big mean = 1.00", ha="right", va="top", **NOTE)
a2.text(0.3, get("size", hi, 1).mean() + 0.02, f"layer {hi}", ha="left", va="center", **NOTE)
a2.annotate(f"layer {lo}", (xg(1), get("size", lo, 1).mean()), (0.3, 0.72), ha="left", va="top",
            arrowprops=dict(shrinkB=1, relpos=(0.1, 1), **LEAD), **NOTE)

a3.set_yscale("log", base=2)
panel(a3, "across", RED)
panel(a3, "along", BLUE, layers=False)
a3.set_ylim(0.09, 6.2)
yt = [0.125, 0.25, 0.5, 1, 2, 4]
a3.set_yticks(yt)
a3.set_yticklabels(["0.125", "0.25", "0.5", "1", "2", "4"])
a3.minorticks_off()
a3.set_ylabel("size of each part, relative to the big mean")
KEYDOT = {**DOT, "ms": 7, "mew": 1.2}
a3.plot([2.85], [4.25], color=RED, **KEYDOT)
a3.text(3.05, 4.25, "the part at right angles to it (noise)", ha="left", va="center", fontsize=9.5, color=INK)
a3.text(3.05, 3.7, "a straight line on this scale: it halves\neach time n is multiplied by 4", ha="left", va="top", linespacing=1.3, **NOTE)
ta = a3.text(8.4, 1.36, "the part along the big mean", ha="right", va="center", fontsize=9.5, color=INK)
xa = a3.transData.inverted().transform((ta.get_window_extent(fig.canvas.get_renderer()).x0, 0))[0]  # left edge of that label
a3.plot([xa - 0.2], [1.36], color=BLUE, **KEYDOT)
a3.text(8.4, 0.885, "full size at every n", ha="right", va="top", **NOTE)
nx = 2 ** float(np.interp(0, [-math.log2(formula("across", 2 ** x).mean() / formula("along", 2 ** x).mean()) for x in XF], XF))
a3.annotate(f"the two parts are equal\nat about {nx:.0f} LoRAs", (xg(nx), formula("along", nx).mean()), (1.0, 0.36), ha="center", va="top",
            linespacing=1.3, arrowprops=dict(shrinkB=7, relpos=(0.6, 1), **LEAD), **NOTE)

SUB = (f"The dots sit on  cosine = 1 / √(1 + ρ/n).\nLargest gap between a dot and the line: {dev['cos']:.3f} (at n = {worst['cos']}).",
       f"The dots sit on  size = √(1 + ρ/n),  so size = 1 / cosine.\nLargest gap: {dev['size']:.2f} (at n = {worst['size']}).",
       "Only the noise shrinks. The shared part is there\nat full size from the first LoRA on.")
for ax, head, s in zip(axs, ("Direction", "Size", "The two parts of the plain mean"), SUB):
    x0 = ax.get_position().x0
    fig.text(x0, PT + 0.085, head, fontsize=12, fontweight="bold", ha="left", va="bottom")
    fig.text(x0, PT + 0.08, s, fontsize=10, color=INK2, ha="left", va="top", linespacing=1.35)

kx, ky = PX[0], 0.835
fig.text(kx, 0.97, "The direction curve and the size curve of the plain mean are one formula", fontsize=14.5, fontweight="bold", va="top")
fig.text(kx, 0.925, "Plain mean of n LoRAs = the big mean at full size + leftover noise at right angles to it. The squared size of that noise is ρ/n.\n"
         "ρ says how many times bigger the noise in one LoRA is than the part all LoRAs share (squared sizes). "
         f"Middle layer: ρ = {np.median(rho):.1f}, so one LoRA is about {100 * np.median(1 / (1 + rho)):.0f}% shared update and "
         f"{100 - 100 * np.median(1 / (1 + rho)):.0f}% its own noise.", fontsize=10.5, color=INK2, va="top", linespacing=1.4)
key = [(dict(color=BLUE, **DOT), "measured", "plain mean, average over the 36 layers"),
       (FORM, "formula", "from each layer's own ρ, then averaged; nothing is fitted to the dots"),
       ({**THIN, "lw": 1.4, "color": "#bdbcb6"}, "single layers", "measured, one thin line per layer")]
rend, x0 = fig.canvas.get_renderer(), kx
wid = lambda t: t.get_window_extent(rend).width / fig.bbox.width
for style, name, text in key:
    dot = style.get("marker") == "o"
    fig.add_artist(Line2D([x0 + 0.005] if dot else [x0, x0 + 0.018], [ky] if dot else [ky, ky], transform=fig.transFigure, **style))
    x0 += 0.016 if dot else 0.026
    t1 = fig.text(x0, ky, name, fontsize=10.5, fontweight="bold", va="center")
    x0 += wid(t1) + 0.008
    t2 = fig.text(x0, ky, text, fontsize=9.5, color=INK2, va="center")
    x0 += wid(t2) + 0.035

draws = [len(get("cos", 0, n)) for n in NS]
fig.text(kx, 0.018, f"Dots: average over the 36 layers and {min(draws)}–{max(draws)} subsets of LoRAs (16 subsets up to 8 LoRAs, then 12, 8, 6, 4, 2). "
         "The big mean is the average update of 2,348 other LoRAs. ρ per layer is measured from the inner products between pairs\n"
         f"of the 2,860 LoRAs (not from these curves). The formula includes the big mean's own leftover noise, ρ / 2,348. "
         "Right panel: log scale; the red dots are the part of the plain mean that is at right angles to the big mean.",
         fontsize=8.8, color=INK2, va="bottom", linespacing=1.4)
fig.savefig(OUT, dpi=160)
print("saved", OUT)
