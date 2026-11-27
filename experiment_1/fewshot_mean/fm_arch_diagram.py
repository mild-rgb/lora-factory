"""Diagram of the sizes inside Qwen3-8B that this study uses: the residual stream (4,096 numbers per token), the MLP
block's inner neurons (12,288), the down_proj matrix between them (4,096 x 12,288), the rank-8 LoRA beside it, and
the 36 layers. Bar heights are to scale (one unit per 4,096).
Usage: python fm_arch_diagram.py [out.png]
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyBboxPatch, Circle

H = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{H}/fig_qwen3_sizes.png"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "figure.facecolor": SURF,
                     "savefig.facecolor": SURF})
fig, ax = plt.subplots(figsize=(12.6, 7.3))
ax.set_xlim(0, 13.2)
ax.set_ylim(0, 7.7)
ax.set_aspect("equal")
ax.axis("off")

# ---- the 36 layers, with one of them opened up on the right
x0, y0, ch = 0.55, 1.0, 0.15
for i in range(36):
    ax.add_patch(Rectangle((x0, y0 + i * ch), 0.6, ch, fc=BLUE if i == 20 else SURF, ec=INK2, lw=0.6))
ax.text(x0 + 0.3, 7.05, "36 layers", ha="center", va="center", fontsize=11, fontweight="bold")
ax.text(x0 + 0.3, y0 + 36 * ch + 0.12, "layer 35", ha="center", va="bottom", fontsize=9, color=INK2)
ax.text(x0 + 0.3, y0 - 0.12, "layer 0", ha="center", va="top", fontsize=9, color=INK2)
bx0, bx1, by0, by1 = 2.0, 12.9, 0.45, 7.3
ax.add_patch(FancyBboxPatch((bx0, by0), bx1 - bx0, by1 - by0, boxstyle="round,pad=0,rounding_size=0.12", fc="none", ec=GRID, lw=1.5))
for yy, yc in ((by0, y0 + 20 * ch), (by1, y0 + 21 * ch)):
    ax.plot([x0 + 0.6, bx0], [yc, yy], color=GRID, lw=1.2)
ax.text(bx0 + 0.25, by1 - 0.3, "Inside one layer: the MLP block", ha="left", va="center", fontsize=11, fontweight="bold")

# ---- residual stream along the bottom
ys = 1.25
ax.annotate("", xy=(12.6, ys), xytext=(2.35, ys), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=5, shrinkA=0, shrinkB=0, mutation_scale=22))
ax.text(2.4, ys - 0.28, "residual stream: 4,096 numbers per token", ha="left", va="top", fontsize=10)
ax.text(12.6, ys - 0.28, "to the next layer", ha="right", va="top", fontsize=9, color=INK2)

# ---- the MLP block: bar heights to scale, 1 unit per 4,096
yc, u = 4.5, 1.0
xa, xb, xc, w = 3.0, 5.4, 8.6, 0.4          # left edges of the three bars
A = (yc - 0.5 * u, yc + 0.5 * u)            # 4,096
B = (yc - 1.5 * u, yc + 1.5 * u)            # 12,288
ax.add_patch(Polygon([(xa + w, A[0]), (xa + w, A[1]), (xb, B[1]), (xb, B[0])], fc=BLUE, alpha=0.13, ec="none"))
ax.add_patch(Polygon([(xb + w, B[0]), (xb + w, B[1]), (xc, A[1]), (xc, A[0])], fc=BLUE, alpha=0.13, ec="none"))
ax.add_patch(Polygon([(xb + w, B[0]), (xb + w, B[1]), (xc, A[1]), (xc, A[0])], fc="none", ec=BLUE, lw=1.6))
for x, (lo, hi) in ((xa, A), (xb, B), (xc, A)):
    ax.add_patch(Rectangle((x, lo), w, hi - lo, fc=BLUE, ec=SURF, lw=1.5))
ax.text(xa + w / 2, A[1] + 0.12, "4,096", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
ax.text(xb + w / 2, B[1] + 0.42, "12,288 inner neurons", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
ax.text(xb + w / 2, B[1] + 0.12, "three times as many", ha="center", va="bottom", fontsize=9, color=INK2)
ax.text(xc + w / 2, A[1] + 0.12, "4,096", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
ax.text((xa + w + xb) / 2 + 0.1, yc, "gate_proj\nand up_proj\n4,096 → 12,288", ha="center", va="center", fontsize=9.5, linespacing=1.4)
ax.text((xb + w + xc) / 2 - 0.15, yc + 0.28, "down_proj", ha="center", va="center", fontsize=11.5, fontweight="bold")
ax.text((xb + w + xc) / 2 - 0.15, yc - 0.3, "12,288 → 4,096\none matrix, 4,096 × 12,288\n(about 50 million weights)", ha="center", va="center",
        fontsize=9.5, linespacing=1.4)
# in from the stream, out to the stream
ax.annotate("", xy=(xa + w / 2, A[0] - 0.04), xytext=(xa + w / 2, ys + 0.08), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.6, mutation_scale=14))
xo = 11.0
ax.plot([xc + w + 0.04, xo], [yc, yc], color=INK2, lw=1.6)
ax.annotate("", xy=(xo, ys + 0.3), xytext=(xo, yc), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.6, mutation_scale=14, shrinkA=0))
ax.add_patch(Circle((xo, ys), 0.26, fc=SURF, ec=INK2, lw=1.6, zorder=5))
ax.text(xo, ys, "+", ha="center", va="center", fontsize=15, color=INK2, zorder=6)
ax.text(xo + 0.2, (yc + ys) / 2 + 0.3, "added back\nto the stream", ha="left", va="center", fontsize=9, color=INK2, linespacing=1.35)
ax.text(xa + w / 2 + 0.18, (A[0] + ys) / 2, "read from\nthe stream", ha="left", va="center", fontsize=9, color=INK2, linespacing=1.35)

# ---- the LoRA: a narrow path beside down_proj, 12,288 -> 8 -> 4,096
xn, yn = 7.0, 2.45
ax.add_patch(Polygon([(xb, B[0]), (xb + w, B[0]), (xn, yn + 0.045), (xn, yn - 0.045)], fc=ORANGE, ec="none"))
ax.add_patch(Polygon([(xn, yn - 0.045), (xn, yn + 0.045), (xc, A[0]), (xc + w, A[0])], fc=ORANGE, ec="none"))
ax.add_patch(Circle((xn, yn), 0.2, fc=SURF, ec=ORANGE, lw=1.8, zorder=5))
ax.text(xn, yn, "8", ha="center", va="center", fontsize=10, fontweight="bold", zorder=6)
ax.text(xn, yn - 0.3, "LoRA, rank 8: 12,288 → 8 → 4,096\nthe small trained update beside down_proj", ha="center", va="top", fontsize=9.5, linespacing=1.4)

fig.text(0.012, 0.012, "Qwen3-8B. Bar heights are to scale. Each layer also has an attention block, not shown. "
         "In this study, the “input” of a layer means the 12,288 inner-neuron values that feed down_proj.", fontsize=8.5, color=INK2)
fig.suptitle("Qwen3-8B: where the 4,096 and the 12,288 are", x=0.012, ha="left", fontsize=12.5)
fig.tight_layout(rect=(0, 0.03, 1, 0.965))
fig.savefig(OUT, dpi=160)
print("saved", OUT)
