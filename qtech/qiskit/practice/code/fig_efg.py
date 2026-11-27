"""Histogram for part e) from data/efg_results.json (written by run_efg.py).
Run from practice/:  python code/fig_efg.py
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
r = json.loads((ROOT / "data" / "efg_results.json").read_text())

BLUE, GRAY, INK, MUTED = "#2a78d6", "#52514e", "#0b0b0b", "#8a8984"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "Latin Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
})

N = r["shots"]; c0 = r["counts"].get("0", 0); c1 = r["counts"].get("1", 0)
p0 = c0 / N; s = np.sqrt(p0 * (1 - p0) / N)
print(f"p0 = {p0:.4f} +- {s:.4f};  alpha = {2*p0-1:.4f} +- {2*s:.4f};  eps = {2*(1-p0):.4f} +- {2*s:.4f}")

fig, ax = plt.subplots(figsize=(3.4, 3.0))
x = np.arange(2)
ax.bar(x, [c0, c1], width=0.55, color=BLUE, label=f"{r['backend']} ({N} shots)", zorder=2)
ax.hlines([N, 0], x - 0.36, x + 0.36, colors=GRAY, linestyles="--", lw=1.5, label="ideal", zorder=3)
ax.text(x[0], c0 - 120, f"{c0}", ha="center", va="top", color="white", fontsize=9)   # inside tall bar
ax.text(x[1], c1 + 60, f"{c1}", ha="center", va="bottom", color=INK, fontsize=9)
ax.set_xticks(x, [r"$|0\rangle$", r"$|1\rangle$"])
ax.set_xlabel("Ancilla outcome"); ax.set_ylabel("Counts")
ax.set_ylim(0, N * 1.08)
ax.grid(axis="y", color="#e6e5e1", lw=0.6, zorder=0)
ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.savefig(ROOT / "figures" / "hist_hardware_e.pdf", bbox_inches="tight")
