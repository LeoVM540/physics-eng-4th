# Reproduces the fit cells of the notebook (protocol A, cell "Fit ... T1"; protocol B, cell "Fit ... T2 and Delta")
# from the saved counts in data/, and saves the same plots as PDF for the report.
# Run from practice2/:  python code/fit_figures.py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

T1_ibm, T2_ibm = 225, 196          # µs, backend.properties() of ibm_marrakesh qubit 2 on 6 Dec 2026 (notebook setup cell)

# ---------------- Protocol A ----------------
taus, counts, shots = np.loadtxt("data/protocolA_T1.csv", delimiter=",", unpack=True)
SHOTS = int(shots[0])
Pe_t = counts / SHOTS

model = lambda t, A, T1, B: A * np.exp(-t / T1) + B

P_c = np.clip(Pe_t, 0.5 / SHOTS, 1 - 0.5 / SHOTS)
sig = np.sqrt(P_c * (1 - P_c) / SHOTS)

guess = [Pe_t[0] - Pe_t[-1], taus[np.argmin(abs(Pe_t - Pe_t[0] / np.e))], Pe_t[-1]]
popt, pcov = curve_fit(model, taus, Pe_t, p0=guess, sigma=sig, absolute_sigma=True)
A, T1_fit, B = popt
dA, dT1, dB = np.sqrt(np.diag(pcov))

chi2 = np.sum(((Pe_t - model(taus, *popt)) / sig) ** 2)
dof = len(taus) - len(popt)
scale = max(1, np.sqrt(chi2 / dof))
print(f"A  = {A:.3f} ± {dA * scale:.3f}")
print(f"B  = {B:.4f} ± {dB * scale:.4f}")
print(f"T1 = {T1_fit:.1f} ± {dT1 * scale:.1f} µs   (IBM reports {T1_ibm:.0f} µs)")
print(f"chi2/dof = {chi2:.1f}/{dof}   scale = {scale:.2f}")

tt = np.linspace(0, taus[-1], 400)
plt.figure()
plt.errorbar(taus, Pe_t, yerr=sig, fmt=".", capsize=2, label="ibm data")
plt.plot(tt, model(tt, *popt), "k-", label=rf"fit $A e^{{-\tau/T_1}} + B$, $T_1 = {T1_fit:.0f} \pm {dT1 * scale:.0f}$ µs")
plt.xlabel("delay τ (µs)"); plt.ylabel("$P_1$"); plt.title("T1"); plt.legend()
plt.savefig("figures/T1_fit.pdf", bbox_inches="tight")

# ---------------- Protocol B ----------------
taus_B, counts_B, shots_B = np.loadtxt("data/protocolB_Ramsey.csv", delimiter=",", unpack=True)
SHOTS_B, T_END_B = int(shots_B[0]), taus_B[-1]
Pe_B = counts_B / SHOTS_B

model_B = lambda t, A, T2, Delta, B: A * np.exp(-t / T2) * np.cos(Delta * t) + B

P_c = np.clip(Pe_B, 0.5 / SHOTS_B, 1 - 0.5 / SHOTS_B)
sig_B = np.sqrt(P_c * (1 - P_c) / SHOTS_B)

freqs = np.fft.rfftfreq(len(taus_B), d=taus_B[1] - taus_B[0])
Delta_guess = 2 * np.pi * freqs[np.argmax(np.abs(np.fft.rfft(Pe_B - Pe_B.mean()))[1:]) + 1]
guess_B = [Pe_B[0] - Pe_B.mean(), T_END_B / 3, Delta_guess, Pe_B.mean()]
popt_B, pcov_B = curve_fit(model_B, taus_B, Pe_B, p0=guess_B, sigma=sig_B, absolute_sigma=True)
A_B, T2_fit, Delta_fit, B_B = popt_B
Delta_fit = abs(Delta_fit)
dA_B, dT2, dDelta, dB_B = np.sqrt(np.diag(pcov_B))

chi2_B = np.sum(((Pe_B - model_B(taus_B, *popt_B)) / sig_B) ** 2)
dof_B = len(taus_B) - len(popt_B)
scale_B = max(1, np.sqrt(chi2_B / dof_B))
print(f"A  = {A_B:.3f} ± {dA_B * scale_B:.3f}")
print(f"B  = {B_B:.3f} ± {dB_B * scale_B:.3f}")
print(f"T2 = {T2_fit:.2f} ± {dT2 * scale_B:.2f} µs   (IBM reports {T2_ibm:.0f} µs)")
print(f"Δ  = {Delta_fit:.4f} ± {dDelta * scale_B:.4f} rad/µs  ->  Δ/2π = {Delta_fit / (2 * np.pi) * 1e3:.2f} ± {dDelta * scale_B / (2 * np.pi) * 1e3:.2f} kHz")
print(f"chi2/dof = {chi2_B:.1f}/{dof_B}")

Gphi = 1 / T2_fit - 1 / (2 * T1_fit)
dGphi = np.sqrt((dT2 * scale_B / T2_fit**2) ** 2 + (dT1 * scale / (2 * T1_fit**2)) ** 2)
print(f"Γφ = {Gphi:.4f} ± {dGphi:.4f} µs^-1  (1/Γφ = {1 / Gphi:.1f} µs);  Γ1/2 = {1 / (2 * T1_fit):.4f} µs^-1")
print(f"IBM: Γφ = {1 / T2_ibm - 1 / (2 * T1_ibm):.4f} µs^-1 (1/Γφ = {1 / (1 / T2_ibm - 1 / (2 * T1_ibm)):.0f} µs)")
print(f"oscillation period 2π/Δ = {2 * np.pi / Delta_fit:.1f} µs")

tt = np.linspace(0, taus_B[-1], 400)
plt.figure()
plt.errorbar(taus_B, Pe_B, yerr=sig_B, fmt=".", capsize=2, label="ibm data")
plt.plot(tt, model_B(tt, *popt_B), "k-", label=rf"fit $A e^{{-\tau/T_2}}\cos(\Delta\tau) + B$, $T_2 = {T2_fit:.1f} \pm {dT2 * scale_B:.1f}$ µs")
plt.xlabel("delay τ (µs)"); plt.ylabel("$P_1$"); plt.title("T2 and Δ"); plt.legend()
plt.savefig("figures/T2_fit.pdf", bbox_inches="tight")
