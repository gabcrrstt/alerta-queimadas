"""Cover image for the README and link previews: python tools/cover.py -> docs/cover.png"""
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
BG, PANEL, PANEL2, INK, MUTED = "#070b16", "#101830", "#131d3d", "#eef2ff", "#a7b2d4"
TEAL, CORAL, AMBER, PINK = "#2dd4bf", "#fb8c7a", "#f5c069", "#f472b6"
model = json.loads((ROOT / "docs" / "model.json").read_text())

fig = plt.figure(figsize=(12, 6.3), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, 6.3); ax.axis("off")
ax.imshow([[i] for i in range(256)], extent=[0, 12, 0, 6.3], aspect="auto",
          cmap=LinearSegmentedColormap.from_list("bg", [PANEL2, BG]), zorder=0)
rnd = random.Random(11)
for _ in range(70):
    ax.add_patch(Circle((rnd.uniform(0, 12), rnd.uniform(0, 6.3)), rnd.uniform(.008, .03), color=INK, alpha=rnd.uniform(.15, .55), zorder=1))
ax.text(0.6, 5.3, "DAILY · INPE · PORTO VELHO", color=PINK, fontsize=13, family="DejaVu Sans Mono", va="center")
ax.text(0.6, 4.45, "Alerta de Queimadas", color=INK, fontsize=31, fontweight="bold", va="center")
ax.text(0.6, 3.75, "next-day fire hotspot forecast", color=TEAL, fontsize=17, family="DejaVu Sans Mono", va="center")
m, b = model["model"], model["baseline"]
for k, (val, lab, col) in enumerate([(f"{m['mae']:.1f}", f"mean error (rule: {b['mae']:.1f})", CORAL),
                                     (f"{m['r2']:.3f}", f"R² (rule: {b['r2']:.3f})", AMBER)]):
    y = 2.6 - k * 1.0
    ax.text(0.6, y, val, color=col, fontsize=30, fontweight="bold", va="center")
    ax.text(2.45, y, lab, color=MUTED, fontsize=13, family="DejaVu Sans Mono", va="center")
ax.text(0.6, 0.55, "Python · scikit-learn · GitHub Actions · Pages", color=MUTED, fontsize=12.5, va="center")
# right: last part of the test period, real vs forecast
test = model["test"][-260:]
ax.add_patch(FancyBboxPatch((6.9, 0.6), 4.7, 5.1, boxstyle="round,pad=0,rounding_size=.25", fc=PANEL, ec=(.65, .7, .83, .25), lw=1.5, zorder=2))
inner = fig.add_axes([7.45 / 12, 0.95 / 6.3, 3.95 / 12, 4.3 / 6.3]); inner.set_facecolor("none")
inner.plot([t["real"] for t in test], color=TEAL, lw=1.6, label="real")
inner.plot([t["pred"] for t in test], color=CORAL, lw=1.6, label="forecast")
inner.set_xticks([]); inner.tick_params(colors=MUTED, labelsize=9)
for s in ("top", "right", "bottom"): inner.spines[s].set_visible(False)
inner.spines["left"].set_color((.65, .7, .83, .3))
inner.legend(frameon=False, labelcolor=MUTED, fontsize=10, loc="upper left")
inner.set_title(f"{test[0]['d']} → {test[-1]['d']}", color=MUTED, fontsize=10, family="DejaVu Sans Mono", loc="right")
fig.savefig(ROOT / "docs" / "cover.png", dpi=100, facecolor=BG)
print("wrote docs/cover.png")
