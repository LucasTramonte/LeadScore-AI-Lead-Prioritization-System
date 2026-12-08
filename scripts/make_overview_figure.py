"""Hand-drawn, black-and-white overview of what the lead score does, for non-technical readers.

Reads numbers from outputs/evaluation (run scripts/evaluate.py first). Output: docs/img/overview.png
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "outputs" / "evaluation"
OUT = ROOT / "docs" / "img" / "overview.png"

metrics = json.loads((EVAL / "metrics.json").read_text(encoding="utf-8"))
gain = pd.read_csv(EVAL / "gain_table.csv")
cap20 = metrics["kpis"]["capacities"]["0.2"]["capture"][0]
cap30 = metrics["kpis"]["capacities"]["0.3"]["capture"][0]
extra30 = metrics["kpis"]["capacities"]["0.3"]["incremental_per_100"][0]

plt.rcParams.update({"font.family": ["Ink Free", "Segoe Print", "Comic Sans MS"], "path.sketch": (1.2, 90, 14)})
fig = plt.figure(figsize=(8, 6), dpi=200)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 75)
ax.axis("off")
ink = "#1a1a1a"


def box(x, y, w, h, text, size=13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc="white", ec=ink, lw=1.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=ink, linespacing=1.15)


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.8, color=ink))


ax.text(50, 71, "Who should sales call first?", ha="center", fontsize=22, color=ink, weight="bold")

box(3, 49, 26, 15, "100 new leads\nall look alike")
box(37, 49, 26, 15, "The score ranks\nthem by chance\nof buying")
box(71, 49, 26, 15, "Sales works the\nlist from the top")
arrow(30, 56.5, 36, 56.5)
arrow(64, 56.5, 70, 56.5)

# sketch of the gain curve
gx0, gy0, gw, gh = 16, 9, 36, 30
x = np.r_[0, gain["decile"].to_numpy() / 10]
y = np.r_[0, gain["cumulative_capture"].to_numpy()]
ax.plot([gx0, gx0, gx0 + gw], [gy0 + gh, gy0, gy0], color=ink, lw=1.8)
ax.plot([gx0, gx0 + gw], [gy0, gy0 + gh], color=ink, lw=1.4, ls="--")
ax.plot(gx0 + x * gw, gy0 + y * gh, color=ink, lw=2.8)
ax.text(gx0 + gw / 2, gy0 - 6.2, "share of leads worked (best first)", ha="center", fontsize=11, color=ink)
ax.text(gx0 - 10, gy0 + gh / 2, "share of sales won", rotation=90, ha="center", va="center", fontsize=11, color=ink)
ax.text(gx0 + gw * 0.62, gy0 + gh * 0.28, "by chance", fontsize=11, color=ink, rotation=34)
ax.text(gx0 + 3, gy0 + gh * 0.92, "with the score", fontsize=12, color=ink, weight="bold")
px, py = gx0 + 0.3 * gw, gy0 + cap30 * gh
ax.plot([px], [py], "o", color=ink, ms=8)
ax.plot([px, px], [gy0, py], color=ink, lw=1, ls=":")
ax.plot([gx0, px], [py, py], color=ink, lw=1, ls=":")

# KPI notes
ax.text(58, 33, f"Top 30% of leads\n= {cap30:.0%} of the sales", fontsize=17, color=ink, weight="bold", va="center")
ax.text(gx0 - 0.8, py, f"{cap30:.0%}", ha="right", va="center", fontsize=12, color=ink)
ax.text(px, gy0 - 1.8, "30%", ha="center", va="top", fontsize=12, color=ink)
ax.text(58, 22, f"Top 20% = {cap20:.0%}, not 20%", fontsize=13, color=ink, va="center")
ax.text(58, 16.5, f"About {extra30:.0f} extra sales per 100\ncalls versus calling at random", fontsize=13, color=ink, va="center")
ax.text(58, 8, "Honest limit: a ranking tool,\nnot a revenue forecast", fontsize=12.5, color=ink, va="center", style="italic")

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, facecolor="white")
print("wrote", OUT)
