"""Figure and fits for part k): error eps vs delay tau.

Data: job dc21i2ds2omc738b8ia0 (ibm_marrakesh, qubits 7,5,6, 4096 shots per point),
copied from the "j)-k) Automatic delay sweep" cells of qiskit_practice_swap_test.ipynb.
Run from practice/:  python code/fig_k.py

All fits are weighted by the shot-noise (binomial) uncertainty of each point,
sigma_eps = 2 sqrt(p0 (1 - p0) / N).

Models (overlap = 1 - eps; the factor (1 - eps0) is the fraction of the overlap that
survives the gate and readout errors, which are already there at tau = 0):
  combined (ansatz of the course):  eps = 1 - (1 - eps0) cos^2(a tau) exp(-b tau)
  detuning only:                    eps = 1 - (1 - eps0) cos^2(a tau)
  decay only:                       eps = 1 - (1 - eps0) exp(-b tau)
  exact detuning + dephasing:       eps = 1 - (1 - eps0) [1 + cos(2 a tau) exp(-b tau)] / 2
  dephasing prediction (no fit):    the exact model with a = 0 and b = 1/T2_5 + 1/T2_6
For a pure relative phase phi = Delta tau, the overlap is cos^2(phi/2), so a = Delta/2.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N = 4096
tau = np.array([0, 4, 8, 12, 16, 20], dtype=float)           # us
c0 = np.array([3840, 3753, 3562, 3318, 3135, 2828])
p0 = c0 / N
eps = 2 * (1 - p0)
sig = 2 * np.sqrt(p0 * (1 - p0) / N)                          # shot noise on eps

models = {
    "combined": (lambda t, a, b, e0: 1 - (1 - e0) * np.cos(a * t) ** 2 * np.exp(-b * t),
                 [0.03, 0.01, 0.12], ["a", "b", "eps0"]),
    "detuning": (lambda t, a, e0: 1 - (1 - e0) * np.cos(a * t) ** 2,
                 [0.03, 0.12], ["a", "eps0"]),
    "decay":    (lambda t, b, e0: 1 - (1 - e0) * np.exp(-b * t),
                 [0.01, 0.12], ["b", "eps0"]),
    "exact":    (lambda t, a, b, e0: 1 - (1 - e0) * 0.5 * (1 + np.cos(2 * a * t) * np.exp(-b * t)),
                 [0.03, 0.01, 0.12], ["a", "b", "eps0"]),
}
fits = {}
for name, (f, guess, labels) in models.items():
    P, C = curve_fit(f, tau, eps, p0=guess, sigma=sig, absolute_sigma=True, maxfev=20000)
    dP = np.sqrt(np.diag(C))
    chi2 = np.sum(((eps - f(tau, *P)) / sig) ** 2)
    fits[name] = (f, P, dP)
    pars = ", ".join(f"{l} = {v:.4f} +- {e:.4f}" for l, v, e in zip(labels, P, dP))
    print(f"{name:9s}: {pars},  chi2/dof = {chi2:.1f}/{len(tau) - len(P)}")

a, da = fits["combined"][1][0], fits["combined"][2][0]
eps0 = fits["combined"][1][2]
print(f"relative detuning Delta = 2a = {2 * a:.3f} +- {2 * da:.3f} rad/us"
      f"  ->  Delta/2pi = {2 * a / (2 * np.pi) * 1e3:.1f} +- {2 * da / (2 * np.pi) * 1e3:.1f} kHz")
print(f"eps maximal at tau = pi/(2a) = {np.pi / (2 * a):.0f} us, back to eps0 at pi/a = {np.pi / a:.0f} us")

T2_5, T2_6 = 205.0, 366.0                                     # us, Table 2
G = 1 / T2_5 + 1 / T2_6
eps_deph = lambda t: 1 - (1 - eps0) * 0.5 * (1 + np.exp(-G * t))
print(f"1/T2_5 + 1/T2_6 = {G:.4f} 1/us;  dephasing only: eps(20 us) = {eps_deph(20):.3f}, "
      f"never above (1 + eps0)/2 = {(1 + eps0) / 2:.3f};  measured {eps[-1]:.3f} +- {sig[-1]:.3f}")

# Same plot as cell 4) of the notebook (default matplotlib style)
tt = np.linspace(0, 20, 200)
f_fit, P_fit, _ = fits["combined"]
plt.errorbar(tau, eps, yerr=sig, fmt='o', capsize=2, label='hardware')
plt.plot(tt, f_fit(tt, *P_fit), 'k-', label=r'fit $1-(1-\varepsilon_0)\cos^2(a\tau)e^{-b\tau}$')
plt.xlabel(r'$\tau$ ($\mu$s)'); plt.ylabel(r'$\varepsilon$'); plt.legend()
plt.savefig(ROOT / "figures" / "eps_vs_tau.pdf", bbox_inches="tight")
