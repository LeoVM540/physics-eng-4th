"""Figures for parts i) and j).

- lattice_far_qubit.pdf: part of the ibm_marrakesh lattice (coupling map from qiskit's FakeMarrakesh,
  no connection to IBM), marking the qubits at distance 5 from qubits 7 and 5.
- counts_i.pdf, counts_j.pdf: counts copied from qiskit_practice_swap_test.ipynb
  (jobs dc2125ts2omc738b81sg, dc21dods2omc738b8do0, dc21i2ds2omc738b8ia0; 4096 shots each).
Run from practice/:  python code/fig_ij.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh

OUT = Path(__file__).resolve().parent.parent / "figures"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
GRAY, LIGHT, INK, MUTED = "#52514e", "#d6d5d0", "#0b0b0b", "#8a8984"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "Latin Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
})

# ---------------- lattice ----------------
backend = FakeMarrakesh()
cm = backend.coupling_map
edges = {tuple(sorted(e)) for e in cm.get_edges()}

def pos(q):
    """Heron layout: rows of 16 qubits (20r .. 20r+15), bridge qubits 20r+16 .. 20r+19 below them."""
    block, off = divmod(q, 20)
    if off < 16:
        return off, -2 * block
    col = [n % 20 for n in cm.neighbors(q) if n % 20 < 16][0]
    return col, -2 * block - 1

shown = [q for q in range(backend.num_qubits) if q < 56]          # rows 0-2 and the bridges between them
A = {q for q in shown if cm.distance(7, q) == 5}
B = {q for q in shown if cm.distance(5, q) == 5}
path_edges = set()
for src in (7, 5):
    p = list(cm.shortest_undirected_path(src, 24))
    path_edges |= {tuple(sorted(e)) for e in zip(p, p[1:])}

fig, ax = plt.subplots(figsize=(6.4, 2.9))
for a, b in edges:
    if a in shown and b in shown:
        (x1, y1), (x2, y2) = pos(a), pos(b)
        on_path = (a, b) in path_edges
        ax.plot([x1, x2], [y1, y2], color=ORANGE if on_path else LIGHT,
                lw=2.2 if on_path else 1.2, ls="--" if on_path else "-", zorder=1)
for q in shown:
    x, y = pos(q)
    if q in (7, 5, 6):
        face, edge, size = BLUE, "white", 15
    elif q == 24:
        face, edge, size = ORANGE, "white", 17
    else:
        face, edge, size = "white", MUTED, 12
    ax.plot(x, y, "o", ms=size, mfc=face, mec=edge, mew=1.0, zorder=3)
    if q != 24 and (q in A or q in B):
        if q in A:
            ax.plot(x, y, "o", ms=size + 4, mfc="none", mec=AQUA, mew=2.0, zorder=2)
        if q in B:
            ax.plot(x, y, "s", ms=size + 3, mfc="none", mec=VIOLET, mew=2.0, zorder=2)
    ax.text(x, y, str(q), ha="center", va="center", fontsize=6.5,
            color="white" if q in (7, 5, 6, 24) else INK, zorder=4)
ax.set_aspect("equal"); ax.axis("off")
ax.set_xlim(-0.8, 15.8); ax.set_ylim(-4.7, 0.7)
ax.legend(handles=[
    Line2D([], [], marker="o", ls="", ms=9, mfc=BLUE, mec="white", label="optimal qubits 7, 5, 6"),
    Line2D([], [], marker="o", ls="", ms=10, mfc="none", mec=AQUA, mew=2, label="distance 5 from 7"),
    Line2D([], [], marker="s", ls="", ms=9, mfc="none", mec=VIOLET, mew=2, label="distance 5 from 5"),
    Line2D([], [], marker="o", ls="", ms=10, mfc=ORANGE, mec="white", label="distance 5 from both: 24"),
    Line2D([], [], color=ORANGE, ls="--", lw=2, label="shortest paths to 24"),
], frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
fig.savefig(OUT / "lattice_far_qubit.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------- count plots ----------------
def counts_plot(name, series, colors):
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    x = np.arange(2); w = 0.36
    for k, ((label, c), col) in enumerate(zip(series, colors)):
        xs = x + (k - 0.5) * (w + 0.04)
        ax.bar(xs, c, width=w, color=col, label=label, zorder=2)
        for xi, v in zip(xs, c):
            ax.text(xi, v + 60, str(v), ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x, [r"$|0\rangle$", r"$|1\rangle$"])
    ax.set_xlabel("Ancilla outcome"); ax.set_ylabel("Counts")
    ax.set_ylim(0, 4600)
    ax.grid(axis="y", color="#e6e5e1", lw=0.6, zorder=0)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)

counts_plot("counts_i.pdf", [("optimal (7, 5, 6)", [3800, 296]), ("distant (7, 5, 24)", [3150, 946])],
            [BLUE, ORANGE])
counts_plot("counts_j.pdf", [(r"$\tau = 0$", [3840, 256]), (r"$\tau = 20\,\mu$s", [2828, 1268])],
            [BLUE, ORANGE])
print("written: lattice_far_qubit.pdf, counts_i.pdf, counts_j.pdf")
