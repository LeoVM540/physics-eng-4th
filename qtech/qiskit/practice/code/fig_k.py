"""Figure for part k): epsilon vs delay, with the fit eps = sin^2(a tau + b).

Data: job dc21i2ds2omc738b8ia0 (ibm_marrakesh, qubits 7,5,6, 4096 shots per point),
copied from the "j)-k) Automatic delay sweep" cells of qiskit_practice_swap_test.ipynb.
Run from practice/:  python code/fig_k.py
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
tau = np.array([0, 4, 8, 12, 16, 20], dtype=float)
c0 = np.array([3840, 3753, 3562, 3318, 3135, 2828])
eps = 2 * (1 - c0 / 4096)

f = lambda t, a, b: np.sin(a * t + b) ** 2
(a, b), _ = curve_fit(f, tau, eps, p0=[0.005, 0.3])
print(f"a = {a:.4g} 1/us, b = {b:.4g}")

BLUE, GRAY, INK, MUTED = "#2a78d6", "#52514e", "#0b0b0b", "#8a8984"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "Latin Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
})
fig, ax = plt.subplots(figsize=(3.6, 2.8))
tt = np.linspace(0, 20, 200)
ax.plot(tt, f(tt, a, b), color=GRAY, lw=1.5,
        label=rf"fit $\sin^2(a\tau+b)$, $a={a:.4f}\,\mu\mathrm{{s}}^{{-1}}$", zorder=1)
ax.plot(tau, eps, "o", ms=6, color=BLUE, mec="white", mew=1.0, label="ibm_marrakesh", zorder=2)
ax.set_xlabel(r"$\tau$ / $\mu$s"); ax.set_ylabel(r"$\varepsilon$")
ax.set_xticks(tau); ax.set_ylim(0, 0.7)
ax.grid(color="#e6e5e1", lw=0.6, zorder=0)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.savefig(ROOT / "figures" / "eps_vs_tau_k.pdf", bbox_inches="tight")
