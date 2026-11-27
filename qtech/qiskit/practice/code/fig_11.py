"""Figures and numbers for section 1.1 of the report.

Data: outputs of qiskit_practice_swap_test.ipynb (StatevectorSampler, 10 000 shots per circuit),
copied from the executed notebook. Run from the practice/ folder:  python code/fig_11.py
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)

BLUE, GRAY, INK, MUTED = "#2a78d6", "#52514e", "#0b0b0b", "#8a8984"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "Latin Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
})

N = 10_000

def overlap2(t1, p1, t2, p2):
    """|<psi|phi>|^2 for U(theta, phi, 0)|0> single-qubit states."""
    ov = np.cos(t1/2)*np.cos(t2/2) + np.exp(1j*(p2 - p1))*np.sin(t1/2)*np.sin(t2/2)
    return abs(ov)**2

pi = np.pi
# (label, theta_psi, phi_psi, theta_phi, phi_phi, measured p1(|0>))  -- notebook output
cases = [
    (r"$|0\rangle,|0\rangle$",   0,    0,   0,    0,     1.0000),
    (r"$|+\rangle,|+\rangle$",   pi/2, 0,   pi/2, 0,     1.0000),
    (r"$|0\rangle,|1\rangle$",   0,    0,   pi,   0,     0.4963),
    (r"$|+\rangle,|-\rangle$",   pi/2, 0,   pi/2, pi,    0.5025),
    (r"$|0\rangle,|+\rangle$",   0,    0,   pi/2, 0,     0.7510),
    ("random",                   1.1,  0.3, 2.0,  -1.2,  0.7165),
    ("general",                  pi/3, 0,   pi/2, pi/4,  8969/N),
]

print(f"{'case':24s} {'alpha':>7s} {'p0_th':>7s} {'p0_sim':>7s} {'sigma':>7s} {'z':>6s}")
alpha, p0_th, p0_sim, sig, z = [], [], [], [], []
for lab, t1, p1, t2, p2, pm in cases:
    a = overlap2(t1, p1, t2, p2); pt = (1 + a)/2
    s = np.sqrt(max(pt*(1 - pt), 0.0)/N)           # binomial sigma from the model (clip rounding < 0)
    zz = (pm - pt)/s if s > 0 else 0.0
    alpha.append(a); p0_th.append(pt); p0_sim.append(pm); sig.append(s); z.append(zz)
    print(f"{lab:24s} {a:7.4f} {pt:7.4f} {pm:7.4f} {s:7.4f} {zz:6.2f}")
alpha, p0_th, p0_sim, sig, z = map(np.array, (alpha, p0_th, p0_sim, sig, z))
mask = sig > 0
chi2 = np.sum(z[mask]**2); nu = mask.sum()
from scipy.stats import chi2 as chi2dist
print(f"chi2 = {chi2:.2f}, nu = {nu}, chi2/nu = {chi2/nu:.2f}, p-value = {chi2dist.sf(chi2, nu):.2f}")

# general case summary
pg = 8969/N; sp = np.sqrt(pg*(1-pg)/N)
print(f"general: p0 = {pg:.4f} +- {sp:.4f}, alpha_exp = {2*pg-1:.4f} +- {2*sp:.4f}, alpha_th = {alpha[-1]:.4f}")

# ---------- Figure 1: histogram of the general case ----------
fig, ax = plt.subplots(figsize=(3.4, 3.6))
meas = [8969, 1031]; exp = [N*p0_th[-1], N*(1 - p0_th[-1])]
x = np.arange(2)
ax.bar(x, meas, width=0.55, color=BLUE, label="simulated (10 000 shots)", zorder=2)
ax.hlines(exp, x - 0.36, x + 0.36, colors=GRAY, linestyles="--", lw=1.5, label=r"expected $N(1\pm\alpha)/2$", zorder=3)
for xi, m in zip(x, meas):
    ax.text(xi, m + 150, f"{m}", ha="center", va="bottom", color=INK, fontsize=9)
ax.set_xticks(x, [r"$|0\rangle$", r"$|1\rangle$"])
ax.set_xlabel("Ancilla outcome"); ax.set_ylabel("Counts")
ax.set_ylim(0, 10500)
ax.grid(axis="y", color="#e6e5e1", lw=0.6, zorder=0)
ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1)
fig.savefig(OUT / "hist_general.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Figure 2: p1(|0>) vs alpha + residuals ----------
fig, (ax, axr) = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.08})
aa = np.linspace(0, 1, 200)
ax.plot(aa, (1 + aa)/2, color=GRAY, lw=1.5, label=r"theory $(1+\alpha)/2$", zorder=1)
ax.errorbar(alpha, p0_sim, yerr=sig, fmt="o", ms=5, color=BLUE, mec="white", mew=1.0,
            capsize=2, elinewidth=1, label="simulated", zorder=2)
ax.set_ylabel(r"$p_1(|0\rangle)$")
ax.set_ylim(0.45, 1.05)
ax.grid(color="#e6e5e1", lw=0.6, zorder=0)
ax.legend(frameon=False, fontsize=8, loc="upper left")

axr.axhline(0, color=GRAY, lw=1)
axr.axhspan(-2, 2, color="#f0efec", zorder=0)
axr.plot(alpha[mask], z[mask], "o", ms=5, color=BLUE, mec="white", mew=1.0, zorder=2)
axr.set_ylabel(r"$z$"); axr.set_xlabel(r"$\alpha=|\langle\psi|\phi\rangle|^2$")
axr.set_ylim(-3, 3); axr.set_yticks([-2, 0, 2])
fig.align_ylabels([ax, axr])
fig.savefig(OUT / "p0_vs_alpha.pdf", bbox_inches="tight"); plt.close(fig)
print("figures written to", OUT)
