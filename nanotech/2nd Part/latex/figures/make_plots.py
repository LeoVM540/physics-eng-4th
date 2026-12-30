"""Computed figures of the 2nd-part notes. Every curve is calculated here from the formulas in the text.

    python make_plots.py              all figures, in parallel
    python make_plots.py set_curves   only the named ones

Output: plots/<name>.pdf. Each function also prints the numbers quoted in the text.
Needs numpy, scipy, matplotlib and the Latin Modern fonts of the TeX installation (found with kpsewhich).
"""
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy import constants as const
from scipy.optimize import brentq

OUT = Path(__file__).resolve().parent / "plots"
FULL = 6.54  # text width of the document, inches

# ---- colours (validated for colour-blind separation) ----
INK, INK2, AXIS = "#191919", "#5f5f5f", "#9a9a9a"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # ordered quantity, light -> dark
ELECTRON, HOLE, DOS, WINDOW = "#C62828", "#1F5FA8", "#0097D6", "#7CB342"

# ---- constants ----
Q = const.e                                   # C
K_EV = const.k / const.e                      # eV/K
KT300 = K_EV * 300.0                          # eV


def style():
    for f in ("lmroman10-regular.otf", "lmroman10-italic.otf", "lmroman10-bold.otf"):
        path = subprocess.run(["kpsewhich", f], capture_output=True, text=True, check=True).stdout.strip()
        font_manager.fontManager.addfont(path)
    mpl.rcParams.update({
        "font.family": "Latin Modern Roman", "mathtext.fontset": "cm", "font.size": 8.5,
        "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.edgecolor": AXIS, "xtick.color": AXIS, "ytick.color": AXIS,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 0, "ytick.minor.size": 0, "lines.linewidth": 1.5,
        "lines.solid_capstyle": "round", "axes.unicode_minus": False, "savefig.pad_inches": 0.02,
    })


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def panel(ax, text):
    ax.set_title(text, loc="left", pad=5)


# =====================================================================================
# Part I: fabrication
# =====================================================================================
def slit_profiles():
    """Light behind a slit: contact and proximity (exact scalar propagation), projection (incoherent imaging)."""
    lam_um, width_um, na = 0.365, 2.0, 0.50
    gaps_um = {"contact": 0.5, "proximity": 10.0}
    dx, n = 0.005, 2**16
    x = (np.arange(n) - n // 2) * dx
    slit = (np.abs(x) <= width_um / 2).astype(complex)
    fx = np.fft.fftfreq(n, dx)

    def propagate(z):  # angular-spectrum method; evanescent waves decay
        h = np.exp(2j * np.pi * z * np.sqrt((1 / lam_um**2 - fx**2).astype(complex)))
        return np.abs(np.fft.ifft(np.fft.fft(slit) * h)) ** 2

    # check against the Fresnel integrals, valid at the larger gap
    from scipy.special import fresnel
    z = gaps_um["proximity"]
    s = np.sqrt(2 / (lam_um * z))
    s2, c2 = fresnel(s * (x + width_um / 2))
    s1, c1 = fresnel(s * (x - width_um / 2))
    analytic = 0.5 * ((c2 - c1) ** 2 + (s2 - s1) ** 2)
    core = np.abs(x) < 3
    err = np.max(np.abs(propagate(z)[core] - analytic[core]))
    assert err < 0.05, err

    nu = np.clip(np.abs(fx) / (2 * na / lam_um), 0, 1)
    mtf = 2 / np.pi * (np.arccos(nu) - nu * np.sqrt(1 - nu**2))
    projection = np.fft.ifft(np.fft.fft(np.abs(slit) ** 2) * mtf).real

    panels = [
        ("Contact", propagate(gaps_um["contact"]), r"gap 0.5 $\mu$m, $W^2/\lambda Z=%.0f$" % (width_um**2 / lam_um / 0.5)),
        ("Proximity", propagate(gaps_um["proximity"]), r"gap 10 $\mu$m, $W^2/\lambda Z=%.1f$" % (width_um**2 / lam_um / 10)),
        ("Projection", projection, r"NA = 0.50, $R=0.45\ \mu$m"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.55), sharey=True, constrained_layout=True)
    for ax, (name, inten, sub) in zip(axes, panels):
        ax.axvspan(-width_um / 2, width_um / 2, color="#ececec", lw=0)
        ax.plot(x, inten, color=BLUE)
        ax.set_xlim(-2.6, 2.6)
        ax.set_ylim(0, 1.75)
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_xlabel(r"position on the wafer ($\mu$m)")
        panel(ax, f"{name}: {sub}")
    axes[0].set_ylabel("intensity / incident")
    save(fig, "slit_profiles")
    for zname, gap in gaps_um.items():
        print(f"  {zname}: Fresnel number {width_um**2/lam_um/gap:.1f}, W_min = 0.7 sqrt(lambda Z) = {0.7*np.sqrt(lam_um*gap):.2f} um")
    print(f"  projection R = 0.61 lambda/NA = {0.61*lam_um/na:.3f} um; max |angular spectrum - Fresnel| = {err:.3f}")


def resolution_map():
    """Half-pitch of each exposure tool against lambda/NA; straight lines are constant k1."""
    tools = [  # label, lambda nm, NA, half pitch nm (table on OPT 23; EUV from OPT 47), label position, ha
        ("g-line", 436, 0.28, 950, (1150, 1500), "right"),
        ("i-line", 365, 0.50, 450, (560, 640), "right"),
        ("KrF", 248, 0.50, 250, (380, 350), "right"),
        ("ArF immersion, NA 1.20", 193, 1.20, 65, (112, 118), "right"),
        ("EUV", 13.5, 0.33, 22, (31, 31), "right"),
        ("KrF, NA 0.70", 248, 0.70, 124, (640, 92), "left"),
        ("ArF dry", 193, 0.93, 90, (480, 56), "left"),
        ("ArF immersion, NA 1.35", 193, 1.35, 38, (285, 32), "left"),
        ("EUV, off-axis", 13.5, 0.33, 18, (74, 11.5), "left"),
    ]
    fig, ax = plt.subplots(figsize=(4.7, 2.7), constrained_layout=True)
    r = np.array([11, 3000.0])
    ax.fill_between(r, 0.25 * r, 1, color="#efefef", lw=0)
    ax.plot(r, 0.25 * r, color=INK2, lw=1.0)
    ax.plot(r, 0.61 * r, color=AXIS, lw=0.8)
    ax.text(12.3, 17.0, r"$k_1=0.61$", ha="left", va="center", color=INK2, fontsize=8)
    ax.text(2750, 17.5, r"below $k_1=0.25$: impossible" "\n" "with a single exposure", ha="right", va="center",
            color=INK2, fontsize=8, linespacing=1.15)
    for name, lam, na, hp, at, ha in tools:
        c = ORANGE if name.startswith("EUV") else BLUE
        ax.plot(lam / na, hp, "o", ms=6, color=c, mec="white", mew=0.8, zorder=3)
        ax.annotate(name, (lam / na, hp), xytext=at, ha=ha, va="center", fontsize=8,
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.5, shrinkA=1, shrinkB=4))
        print(f"  {name:24s} lambda/NA = {lam/na:7.1f} nm, half pitch {hp:4d} nm, k1 = {hp*na/lam:.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(11, 3000)
    ax.set_ylim(8, 2100)
    ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000], ["20", "50", "100", "200", "500", "1000", "2000"])
    ax.set_yticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1000"])
    ax.set_xlabel(r"$\lambda/\mathrm{NA}$ (nm)")
    ax.set_ylabel("half pitch (nm)")
    save(fig, "resolution_map")


def resist_contrast():
    """Thickness of a positive resist left after development against dose."""
    resists = [("i-line resist", 2.5, 100.0, RAMP[1]), ("DUV resist", 7.0, 30.0, RAMP[3])]  # name, gamma, D_f mJ/cm2
    dose = np.logspace(1, 2.3, 600)
    fig, ax = plt.subplots(figsize=(2.75, 1.85), constrained_layout=True)
    for name, gamma, df, c in resists:
        d0 = df / 10 ** (1 / gamma)
        ax.plot(dose, np.clip(1 - gamma * np.log10(dose / d0), 0, 1), color=c)
        print(f"  {name}: gamma {gamma}, D_f {df} -> D_0 = {d0:.1f} mJ/cm2")
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylim(0, 1.08)
    ax.text(18.5, 0.16, "DUV\n" r"$\gamma=7$", ha="right", va="center", fontsize=8)
    ax.text(82, 0.62, "i-line\n" r"$\gamma=2.5$", ha="left", va="center", fontsize=8)
    ax.set_xlabel(r"dose (mJ/cm$^2$)")
    ax.set_ylabel("resist left")
    save(fig, "resist_contrast")


class Material:
    def __init__(self, z, a, rho):
        self.z, self.a, self.rho = z, a, rho          # mean atomic number, mean atomic mass, g/cm3
        self.j = (9.76 * z + 58.5 / z**0.19) * 1e-3   # mean ionisation energy, keV


def trace_electrons(e0_kev, n, t_resist_um, rng, keep):
    """Joy's single-scattering Monte Carlo: screened Rutherford + modified Bethe loss, PMMA on Si, point beam."""
    pmma, si = Material(3.6, 6.67, 1.19), Material(14.0, 28.09, 2.33)
    pos, d, e = np.zeros((n, 3)), np.tile([0.0, 0.0, 1.0], (n, 1)), np.full(n, float(e0_kev))
    alive, back = np.ones(n, bool), np.zeros(n, bool)
    paths = [[(0.0, 0.0)] for _ in range(keep)]
    x_dep, w_dep = [], []                              # lateral position and energy left in the resist
    e_min, zmax = 0.5, 0.0
    while alive.any():
        i = np.flatnonzero(alive)
        p, u, en = pos[i], d[i], e[i]
        in_res = (p[:, 2] < t_resist_um) | ((p[:, 2] == t_resist_um) & (u[:, 2] < 0))
        z = np.where(in_res, pmma.z, si.z)
        a = np.where(in_res, pmma.a, si.a)
        rho = np.where(in_res, pmma.rho, si.rho)
        j = np.where(in_res, pmma.j, si.j)
        alpha = 3.4e-3 * z**0.67 / en
        sigma = 5.21e-21 * (z / en) ** 2 * 4 * np.pi / (alpha * (1 + alpha)) * ((en + 511) / (en + 1024)) ** 2
        mfp_um = a / (const.N_A * rho * sigma) * 1e4
        s = -mfp_um * np.log(rng.random(i.size))
        # stop at the interface or at the surface and draw a new step there (the exponential has no memory)
        znew = p[:, 2] + s * u[:, 2]
        limit = np.full(i.size, np.nan)
        limit = np.where(in_res & (znew > t_resist_um), t_resist_um, limit)
        limit = np.where(~in_res & (znew < t_resist_um), t_resist_um, limit)
        limit = np.where(in_res & (znew < 0), 0.0, limit)
        hit = ~np.isnan(limit)
        s = np.where(hit, (np.where(hit, limit, 0) - p[:, 2]) / np.where(hit, u[:, 2], 1), s)
        new = p + s[:, None] * u
        new[hit, 2] = limit[hit]
        loss = 78500 * rho * z / (a * en) * np.log(1.166 * (en + 0.85 * j) / j) * s * 1e-4
        loss = np.minimum(loss, en)
        x_dep.append(((p[:, 0] + new[:, 0]) / 2)[in_res])
        w_dep.append(loss[in_res])
        en = en - loss
        # new direction, only for real scattering events
        r = rng.random(i.size)
        cosq = 1 - 2 * alpha * r / (1 + alpha - r)
        sinq, phi = np.sqrt(np.clip(1 - cosq**2, 0, 1)), 2 * np.pi * rng.random(i.size)
        ux, uy, uz = u.T
        rt = np.sqrt(np.clip(1 - uz**2, 1e-12, None))
        turned = np.stack([
            ux * cosq + sinq / rt * (ux * uz * np.cos(phi) - uy * np.sin(phi)),
            uy * cosq + sinq / rt * (uy * uz * np.cos(phi) + ux * np.sin(phi)),
            uz * cosq - rt * sinq * np.cos(phi)], axis=1)
        axial = np.abs(uz) > 1 - 1e-9
        turned[axial] = np.stack([sinq * np.cos(phi), sinq * np.sin(phi), np.sign(uz) * cosq], axis=1)[axial]
        turned /= np.linalg.norm(turned, axis=1, keepdims=True)
        u = np.where(hit[:, None], u, turned)
        out = hit & (limit == 0.0)
        pos[i], d[i], e[i] = new, u, en
        back[i[out]] = True
        alive[i] = ~out & (en > e_min)
        zmax = max(zmax, new[:, 2].max())
        for k in i[i < keep]:
            paths[k].append((pos[k, 0], pos[k, 2]))
    return paths, back, np.concatenate(x_dep), np.concatenate(w_dep), zmax


def ebeam_scattering():
    """Electron trajectories at two voltages and the dose really received by isolated and dense lines."""
    t_resist, n, keep = 0.1, 40000, 70
    rng = np.random.default_rng(7)
    res = {e0: trace_electrons(e0, n, t_resist, rng, keep) for e0 in (10, 30)}
    for e0, (_, back, _, _, zmax) in res.items():
        print(f"  {e0} keV: backscattered {back.mean():.3f} (Si, literature 0.17-0.20), deepest point {zmax:.2f} um, "
              f"Kanaya-Okayama range {0.0276*28.09*e0**1.67/(14**0.889*2.33):.2f} um")
        assert 0.13 < back.mean() < 0.24
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.05), gridspec_kw={"width_ratios": [1, 1, 1.45]}, constrained_layout=True)
    for ax, e0 in zip(axes, (10, 30)):
        paths, back = res[e0][0], res[e0][1]
        for flag, c, z in ((False, "#8fb8e8", 1), (True, ELECTRON, 2)):
            for k in range(keep):
                if back[k] == flag:
                    ax.plot(*np.array(paths[k]).T, color=c, lw=0.45, zorder=z)
        ax.axhspan(0, t_resist, color="#c9c9c9", lw=0, zorder=0)
        ax.set_xlim(-6, 6)
        ax.set_ylim(8.2, -0.9)
        ax.annotate("", (0, 0), (0, -0.9), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1, mutation_scale=7))
        ax.set_xlabel(r"lateral position ($\mu$m)")
        panel(ax, f"{e0} kV beam")
    axes[0].set_ylabel(r"depth ($\mu$m)")

    # line-spread function of the energy left in the resist at 30 kV, then a mixed pattern written with one dose
    _, _, xd, wd, _ = res[30]
    dx = 0.02
    edges = np.arange(-20, 20 + dx, dx) - dx / 2
    lsf = np.histogram(np.concatenate([xd, -xd]), bins=edges, weights=np.concatenate([wd, wd]))[0]
    lsf /= lsf[np.abs(edges[:-1] + dx / 2) < 0.1].sum()
    x = np.arange(-8, 12, dx)
    on = np.abs(x + 4) < 0.1
    for c in np.arange(0.1, 10, 0.4):
        on |= np.abs(x - c) < 0.1
    dose = np.convolve(on.astype(float), lsf, mode="same") if lsf.size <= x.size else np.convolve(on, lsf, mode="full")[lsf.size // 2: lsf.size // 2 + x.size]
    iso = dose[np.abs(x + 4) < 0.05].mean()
    dense = np.array([dose[np.abs(x - c) < 0.05].mean() for c in np.arange(0.1, 10, 0.4)])
    ax = axes[2]
    ax.fill_between(x, 0, dose / iso, color=BLUE, lw=0)
    ax.axhline(1, color=INK2, lw=1, dashes=(5, 3))
    ax.set_xlim(-6, 11.5)
    ax.set_ylim(0, 2.0)
    ax.set_yticks([0, 0.5, 1, 1.5])
    ax.text(-4, 1.08, "isolated line", ha="center", fontsize=8)
    ax.text(5, 1.08 * dense.max() / iso, "dense lines", ha="center", fontsize=8)
    ax.set_xlabel(r"position ($\mu$m)")
    ax.set_ylabel("energy received / isolated line")
    panel(ax, "Same beam dose, 30 kV")
    save(fig, "ebeam_scattering")
    print(f"  dense centre / isolated = {dense[len(dense)//2]/iso:.2f}, dense edge / isolated = {dense[0]/iso:.2f}")


def step_coverage():
    """Film on a trench, ballistic arrival with sticking 1 (thin-film limit) against a surface-limited reaction."""
    t0, tilt = 0.17, np.radians(10)
    w = 1.0
    fig, axes = plt.subplots(2, 3, figsize=(FULL * 0.86, 2.95), gridspec_kw={"height_ratios": [1.65, 2.65]}, constrained_layout=True)
    names = ["Evaporation (one direction)", "Sputtering (many directions)", "ALD / CVD (surface reaction)"]
    for row, ar in enumerate((1.0, 2.0)):
        depth = ar * w
        for col, ax in enumerate(axes[row]):
            z = np.linspace(0, depth, 200)
            xb = np.linspace(-w / 2, w / 2, 400)
            if col == 0:
                top, left, right = np.cos(tilt), 0 * z, np.sin(tilt) + 0 * z
                bottom = np.where(xb > -w / 2 + depth * np.tan(tilt), np.cos(tilt), 0.0)
            elif col == 1:
                top = 1.0
                left = right = (1 - np.cos(np.arctan2(w, z))) / 2
                bottom = (np.sin(np.arctan((xb + w / 2) / depth)) + np.sin(np.arctan((w / 2 - xb) / depth))) / 2
            else:
                top, left, right, bottom = 1.0, 1 + 0 * z, 1 + 0 * z, 1 + 0 * xb
            sub = "#d9d9d9"
            ax.fill([-1.25, -w / 2, -w / 2, w / 2, w / 2, 1.25, 1.25, -1.25], [0, 0, -depth, -depth, 0, 0, -depth - 0.3, -depth - 0.3], color=sub, lw=0)
            film = ORANGE
            ax.fill([-1.25, -w / 2 + t0 * left[0], -w / 2 + t0 * left[0], -1.25], [0, 0, t0 * top, t0 * top], color=film, lw=0)
            ax.fill([1.25, w / 2 - t0 * right[0], w / 2 - t0 * right[0], 1.25], [0, 0, t0 * top, t0 * top], color=film, lw=0)
            ax.fill_betweenx(-z, -w / 2, -w / 2 + t0 * left, color=film, lw=0)
            ax.fill_betweenx(-z, w / 2 - t0 * right, w / 2, color=film, lw=0)
            ax.fill_between(xb, -depth, -depth + t0 * bottom, color=film, lw=0)
            ax.set_xlim(-1.25, 1.25)
            ax.set_ylim(-depth - 0.33, 0.3)
            ax.set_aspect("equal")
            ax.axis("off")
            thin = min(left.min(), right.min(), bottom.min()) / top * 100
            if row == 0:
                ax.set_title(names[col], pad=3)
            ax.text(0, -depth - 0.16, f"thinnest point {thin:.0f} %", ha="center", va="center", fontsize=8)
            if col == 0:
                ax.text(-1.33, -depth / 2, f"AR = {ar:.0f}", ha="right", va="center", rotation=90, fontsize=8.5)
            print(f"  AR {ar:.0f} {names[col]:32s} thinnest {thin:5.1f} %  bottom centre {bottom[len(xb)//2]/top*100:5.1f} %")
    save(fig, "step_coverage")


# =====================================================================================
# Part II: why electrons flow
# =====================================================================================
def dos_dimensions():
    """Density of states of a free-electron band in 3, 2, 1 and 0 dimensions."""
    e = np.linspace(0, 1, 4000)
    lv2, lv1, lv0 = [0.12, 0.48], [0.16, 0.38, 0.72], [0.22, 0.47, 0.73, 0.88]
    fig, axes = plt.subplots(1, 4, figsize=(FULL * 0.92, 1.5), sharey=True, constrained_layout=True)
    ax = axes[0]
    ax.fill_betweenx(e, 0, np.sqrt(e), color=DOS, alpha=0.15, lw=0)
    ax.plot(np.sqrt(e), e, color=DOS)
    ax = axes[1]
    g = 0.42 * sum((e > l).astype(float) for l in lv2)
    ax.fill_betweenx(e, 0, g, color=DOS, alpha=0.15, lw=0)
    ax.plot(g, e, color=DOS)
    ax = axes[2]
    g = sum(np.where(e > l, 0.075 / np.sqrt(np.clip(e - l, 1e-4, None)), 0) for l in lv1)
    ax.fill_betweenx(e, 0, g, color=DOS, alpha=0.15, lw=0)
    ax.plot(g, e, color=DOS, lw=1.2)
    ax = axes[3]
    for l in lv0:
        ax.plot([0, 0.9], [l, l], color=DOS)
    for ax, t in zip(axes, (r"3D bulk: $\sqrt{E-E_C}$", "2D well, film: steps", r"1D wire: $1/\sqrt{E-E_i}$", "0D dot: single levels")):
        panel(ax, t)
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel(r"$g(E)$")
    axes[0].set_ylabel(r"energy $E$")
    save(fig, "dos_dimensions")


def filling():
    """States x occupation = carriers, for three positions of the electrochemical potential."""
    ec, ev, kt = 1.0, 0.0, 0.13   # band edges and kT in units of the gap; kT exaggerated on purpose
    e = np.linspace(-0.85, 1.85, 3000)
    gc, gv = np.sqrt(np.clip(e - ec, 0, None)), np.sqrt(np.clip(ev - e, 0, None))
    fig, axes = plt.subplots(1, 3, figsize=(FULL * 0.95, 2.35), sharey=True, constrained_layout=True)
    for ax, (mu, title) in zip(axes, ((0.5, "Intrinsic: $\\mu$ mid-gap"), (0.80, "n-type: $\\mu$ near $E_C$"), (0.20, "p-type: $\\mu$ near $E_V$"))):
        f = 1 / (1 + np.exp((e - mu) / kt))
        ax.plot(gc + 0, np.where(e >= ec, e, np.nan), color=DOS)
        ax.plot(gv + 0, np.where(e <= ev, e, np.nan), color=DOS)
        ax.plot(f, e, color=INK2, lw=1.0)
        ax.fill_betweenx(e, 0, 5 * gc * f, color=ELECTRON, lw=0)
        ax.fill_betweenx(e, 0, 5 * gv * (1 - f), color=HOLE, lw=0)
        ax.axhline(mu, color=INK2, lw=1, dashes=(5, 3))
        ax.set_xlim(0, 1.12)
        ax.set_ylim(-0.8, 1.8)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_yticks([ev, ec], [r"$E_V$", r"$E_C$"])
        ax.set_xlabel(r"$f(E)$ and $g(E)$ (scaled)")
        panel(ax, title)
        ax.text(1.11, mu + 0.04, r"$\mu$", ha="right", va="bottom")
    axes[0].text(0.60, 1.62, r"$g(E)$", ha="right", va="center")
    axes[0].text(0.80, 0.13, r"$f(E)$", ha="right", va="center", color=INK2)
    axes[1].text(0.17, 1.50, "electrons\n" r"$g\,f$", ha="left", va="center", fontsize=8)
    axes[2].text(0.17, -0.50, "holes\n" r"$g\,(1-f)$", ha="left", va="center", fontsize=8)
    axes[0].set_ylabel("electron energy")
    save(fig, "filling")
    print(f"  kT(300 K) = {KT300*1e3:.2f} meV; moving mu by {KT300*np.log(10)*1e3:.1f} meV changes n by a factor 10")


def solar_jv():
    """J-V of the MoO3/LiF silicon cell (one-diode model fitted to the reported Voc, Jsc, FF) and the effect of an HTL."""
    voc, jsc, ff, eta = 0.7164, 37.07, 0.7315, 19.42          # V, mA/cm2, -, % (Bullock 2016, SOL 26)
    t_k, n_id, pin = 298.15, 1.0, 100.0
    vt = K_EV * t_k * n_id
    assert abs(voc * jsc * ff / pin * 100 - eta) < 0.03

    def curve(rs):   # rs in ohm cm2; parametrise with the junction voltage vj
        j0 = jsc / np.expm1(voc / vt)
        vj = np.linspace(-0.25, voc + 0.12, 6000)
        j = j0 * np.expm1(vj / vt) - jsc
        return vj + j * rs * 1e-3, j, j0

    def fill(rs):
        v, j, _ = curve(rs)
        return np.max(-v * j) / (voc * jsc)

    rs = brentq(lambda r: fill(r) - ff, 0.0, 10.0)
    v, j, j0 = curve(rs)
    k = np.argmax(-v * j)
    print(f"  one-diode fit: J0 = {j0:.2e} mA/cm2, Rs = {rs:.2f} ohm cm2, ideal FF (Rs=0) = {fill(0):.3f}")
    print(f"  max power {-v[k]*j[k]:.2f} mW/cm2 at V = {v[k]:.3f} V, J = {-j[k]:.2f} mA/cm2; Voc check {K_EV*t_k*np.log(jsc/j0+1):.4f} V")
    dark_j = j0 * np.expm1(np.linspace(-0.25, 0.86, 3000) / vt)
    dark_v = np.linspace(-0.25, 0.86, 3000) + dark_j * rs * 1e-3

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.35), gridspec_kw={"width_ratios": [1.25, 1]}, constrained_layout=True)
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.axvline(0, color=AXIS, lw=0.6)
    ax.fill([0, v[k], v[k], 0], [0, 0, j[k], j[k]], color=ORANGE, alpha=0.18, lw=0)
    ax.plot(dark_v, dark_j, color=INK2, lw=1.2)
    ax.plot(v, j, color=ORANGE)
    ax.plot([0, voc, v[k]], [-jsc, 0, j[k]], "o", ms=5, color=ORANGE, mec="white", mew=0.8, zorder=4)
    ax.set_xlim(-0.2, 0.92)
    ax.set_ylim(-46, 24)
    ax.set_yticks([-40, -20, 0, 20])
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel(r"voltage $V$ (V)")
    ax.set_ylabel(r"current density $J$ (mA/cm$^2$)")
    ax.text(0.03, -jsc - 1.5, r"$J_{sc}$: contacts at the same $\mu$", va="top", fontsize=8)
    ax.text(voc + 0.025, -5.0, r"$V_{oc}$", fontsize=8.5, ha="left")
    ax.text(v[k] / 2, j[k] / 2, "maximum\npower", ha="center", va="center", fontsize=8)
    ax.text(0.60, 12, "dark", ha="right", fontsize=8)
    ax.text(0.80, 12, "light", ha="left", fontsize=8)
    panel(ax, "Dopant-free Si cell (MoO$_3$ / LiF contacts)")

    d = np.array([0, 10, 20, 30.0])                                    # MoO3 thickness, nm (SOL 28, evaporated layers)
    data = {r"$V_{oc}$": ([0.31, 0.61, 0.72, 0.67], BLUE), "FF": ([0.50, 0.58, 0.65, 0.64], AQUA),
            r"$J_{sc}$": ([14.97, 15.39, 14.66, 13.99], ORANGE)}
    for name, (y, c) in data.items():
        y = np.array(y) / y[0]
        bx.plot(d, y, "o-", color=c, ms=5.5, mec="white", mew=0.8)
        bx.text(31.5, y[-1] - (0.05 if "J" in name else 0), name, va="center", fontsize=8.5)
        print(f"  {name}: relative to no HTL {np.round(y, 2)}")
    bx.axhline(1, color=INK2, lw=0.8, dashes=(5, 3), zorder=0)
    bx.set_xlim(-1, 36)
    bx.set_ylim(0.8, 2.6)
    bx.set_xticks(d, ["none", "10", "20", "30"])
    bx.set_yticks([1, 1.5, 2, 2.5])
    bx.set_xlabel(r"MoO$_3$ hole contact (nm)")
    bx.set_ylabel("value / value without MoO$_3$")
    panel(bx, "a-Si:H cell: adding the hole contact")
    save(fig, "solar_jv")


def tft_curves():
    """Output curves (gradual-channel equations) and transfer curves computed from two densities of states."""
    w_l, mu, ci, vt = 10.0, 0.5, 2.0e-8, 2.0     # -, cm2/Vs, F/cm2, V
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.4), constrained_layout=True)
    vd = np.linspace(0, 22, 800)
    for vg, c in zip((8, 12, 16, 20), RAMP):
        u = vg - vt
        i = np.where(vd < u, w_l * mu * ci * (u * vd - vd**2 / 2), w_l / 2 * mu * ci * u**2) * 1e6
        ax.plot(vd, i, color=c)
        ax.text(22.3, i[-1], rf"$V_G={vg}$ V", va="center", fontsize=8)
        print(f"  V_G = {vg} V: saturation current {i[-1]:.2f} uA at V_D >= {u:.0f} V")
    v = np.linspace(0, 19.0, 200)
    ax.plot(v, w_l / 2 * mu * ci * v**2 * 1e6, color=INK2, lw=1, dashes=(5, 3))
    ax.text(19.4, 18.6, r"pinch-off: $V_D=V_G-V_{Th}$", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xlim(0, 28)
    ax.set_ylim(0, 20.5)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xlabel(r"drain voltage $V_D$ (V)")
    ax.set_ylabel(r"drain current $I_D$ ($\mu$A)")
    panel(ax, "Output: the drain opens the window")

    # charge-sheet model: the gate charge must fill tail states before free states
    kt, g_band, e_f0, vd_lin, leak = KT300, 1.5e14, -0.55, 1.0, 1e-12   # eV, 1/(cm2 eV), eV, V, A
    e = np.linspace(-1.2, 0.8, 8001)
    de = e[1] - e[0]
    tails = [("few tail states", 3e11, 0.028, RAMP[3], 2.2, 2.2e-6), ("many tail states", 2.2e12, 0.085, RAMP[1], 6.4, 5e-9)]
    for name, nt, et, c, tx, ty in tails:
        g_tail = np.where(e < 0, nt / et * np.exp(np.clip(e, None, 0) / et), 0.0)
        g_free = np.where(e >= 0, g_band, 0.0)

        def occ(ef, g):
            return np.sum(g / (1 + np.exp(np.clip((e - ef) / kt, -200, 200)))) * de

        ef = np.linspace(e_f0, 0.06, 700)
        free = np.array([occ(x, g_free) for x in ef])
        tot = free + np.array([occ(x, g_tail) for x in ef])
        vg = (ef - e_f0) + Q * (tot - tot[0]) / ci
        i = w_l * mu * Q * free * vd_lin + leak
        bx.semilogy(vg, i, color=c)
        swing = np.min(np.gradient(vg, np.log10(i))[i > 30 * leak])
        bx.text(tx, ty, name, fontsize=8, ha="left", va="center")
        print(f"  {name}: N_t = {nt:.1e} cm-2, E_t = {et*1e3:.0f} meV -> best swing {swing*1e3:.0f} mV/decade (limit {KT300*np.log(10)*1e3:.1f})")
    bx.set_xlim(-0.5, 20)
    bx.set_ylim(5e-13, 1e-5)
    bx.set_yticks([1e-12, 1e-10, 1e-8, 1e-6])
    bx.set_xticks([0, 5, 10, 15, 20])
    bx.set_xlabel(r"gate voltage $V_G$ (V)")
    bx.set_ylabel(r"$I_D$ at $V_D=1$ V (A)")
    panel(bx, "Transfer: the gate scans the states")
    save(fig, "tft_curves")


def tft_channel():
    """Band edge and local electrochemical potential along the channel (gradual-channel solution)."""
    u, delta0 = 1.0, 0.42                    # V_G - V_Th (unit of energy) and filled depth at the source (exaggerated)
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.15), sharey=True, constrained_layout=True)
    cases = [(0.35, r"linear: $V_D<V_G-V_{Th}$"), (1.0, r"pinch-off: $V_D=V_G-V_{Th}$"), (1.6, r"saturation: $V_D>V_G-V_{Th}$")]
    for ax, (vd, title) in zip(axes, cases):
        end = min(vd, u)
        xp = 1.0 if vd <= u else 0.90
        x = np.linspace(0, xp, 600)
        v = u - np.sqrt(np.clip(u**2 - (u**2 - (u - end) ** 2) * x / xp, 0, None))
        mu, ec = -v, -v - delta0 * (u - v) / u
        ax.fill_between(x, ec, mu, color=ELECTRON, alpha=0.75, lw=0)
        if vd > u:
            xd = np.linspace(xp, 1, 50)
            ecd = -u - (vd - u) * ((xd - xp) / (1 - xp)) ** 1.3 + 0.0
            ax.plot(np.r_[x, xd], np.r_[ec, ecd], color=DOS)
        else:
            ax.plot(x, ec, color=DOS)
        for x0, x1, m in ((-0.17, 0, 0.0), (1.0, 1.17, -vd)):
            ax.fill_between([x0, x1], [m, m], [m - 0.55, m - 0.55], color="#c4c4c4", lw=0)
            ax.plot([x0, x1], [m, m], color=INK, lw=1.2)
        ax.text(-0.085, 0.07, r"$\mu_1$", ha="center", va="bottom")
        ax.text(1.085, -vd + 0.07, r"$\mu_2$", ha="center", va="bottom")
        ax.set_xlim(-0.2, 1.2)
        ax.set_ylim(-2.2, 0.35)
        ax.set_xticks([0, 1], ["source", "drain"])
        ax.set_yticks([])
        panel(ax, title)
        if vd < u:
            ax.text(0.42, -0.70, r"$E_C$", ha="center")
            ax.text(0.5, 0.02, "electrons", ha="center", fontsize=8)
        if vd > u:
            ax.annotate("pinch-off point", (0.90, -1.0), (0.80, -1.62), ha="right", va="center", fontsize=8,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkB=2))
    axes[0].set_ylabel("electron energy")
    save(fig, "tft_channel")


def set_current(ng, v, kt, r1, r2):
    """Orthodox theory of the single-electron transistor. Energies in units of e^2/2C, R in units of r1."""
    n = np.arange(-14, 15)

    def rate(de, r):
        x = np.clip(de / kt, -500, 500)
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.where(np.abs(x) < 1e-9, 1.0, x / np.expm1(x))
        return kt * y / r

    add = 2 * (n - ng) + 1
    rem = -2 * (n - ng) + 1
    a1, a2 = rate(add - v / 2, r1), rate(add + v / 2, r2)
    b1, b2 = rate(rem + v / 2, r1), rate(rem - v / 2, r2)
    logp = np.r_[0, np.cumsum(np.log(a1 + a2)[:-1] - np.log(b1 + b2)[1:])]
    p = np.exp(logp - logp.max())
    p /= p.sum()
    i1, i2 = np.sum(p * (a1 - b1)), np.sum(p * (b2 - a2))
    assert abs(i1 - i2) < 1e-6 * max(1.0, abs(i1))       # what enters from the source leaves to the drain
    return i1


def set_curves():
    """Charging energy against size, Coulomb oscillations and the Coulomb staircase."""
    coul = const.e / (4 * np.pi * const.epsilon_0) * 1e9       # e^2/(4 pi eps0) in eV nm
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2), constrained_layout=True)
    ax = axes[0]
    d = np.logspace(0, 2.3, 200)
    ax.loglog(d, coul / d * 1e3, color=BLUE)
    for t in (300, 77, 4.2):
        ax.axhline(K_EV * t * 1e3, color=INK2, lw=0.8, dashes=(5, 3))
        ax.text(1.12, K_EV * t * 1e3 * 1.13, rf"$kT$ at {t:g} K", fontsize=7.5, color=INK2, va="bottom")
    ax.plot([10, 20], [coul / 10 * 1e3, coul / 20 * 1e3], "o", ms=5.5, color=BLUE, mec="white", mew=0.8)
    ax.text(12.5, coul / 10 * 1e3 * 1.12, "10 nm: 0.144 eV", fontsize=7.5)
    ax.text(25, coul / 20 * 1e3 * 1.08, "20 nm", fontsize=7.5)
    ax.set_xlim(1, 200)
    ax.set_ylim(0.2, 2500)
    ax.set_xticks([1, 10, 100], ["1", "10", "100"])
    ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.set_xlabel("island diameter (nm)")
    ax.set_ylabel(r"$e^2/2C$ (meV)")
    panel(ax, "Cost of one electron")
    print(f"  e^2/(4 pi eps0) = {coul:.4f} eV nm; 10 nm: {coul/10:.4f} eV = {coul/10*const.e:.2e} J; "
          f"20 nm: {coul/20*1e3:.0f} meV = {coul/20/KT300:.1f} kT(300 K); U = kT(300 K) at {coul/KT300:.0f} nm")

    ax = axes[1]
    ng = np.linspace(0, 2, 401)
    v = 0.02
    for dia, c in zip((60, 20, 10, 3), RAMP):
        kt = KT300 / (coul / dia)
        g = np.array([set_current(x, v, kt, 1.0, 1.0) for x in ng]) / v * 2
        ax.plot(ng, g, color=c)
        print(f"  d = {dia} nm at 300 K: kT/(e2/2C) = {kt:.2f}, conductance between {g.min():.3f} and {g.max():.3f} of the high-T value")
        if dia == 60:
            assert g.min() > 0.7                         # high-temperature limit: ohmic, no blockade
    for y, s in ((0.74, "60 nm"), (0.326, "20 nm"), (0.095, "10 nm"), (0.0, "3 nm")):
        ax.text(2.05, y, s, ha="left", va="center", fontsize=7.5)
    ax.set_xlim(0, 2.02)
    ax.set_ylim(-0.02, 1.0)
    ax.set_xticks([0, 0.5, 1, 1.5, 2], ["0", "0.5", "1", "1.5", "2"])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(r"gate voltage $V_G$ (units of $e/C_G$)")
    ax.set_ylabel(r"$G/G_\infty$")
    panel(ax, "Oscillations at 300 K")

    ax = axes[2]
    vv = np.linspace(0, 9, 451)
    for r2, kt, c in ((40.0, 0.03, RAMP[3]),):
        i = np.array([set_current(0.0, x, kt, 1.0, r2) for x in vv])
        ax.plot(vv / 2, i * r2 / 2, color=c)
    ax.set_xlim(0, 4.5)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel(r"$V_{DS}$ (units of $e/C$)")
    ax.set_ylabel(r"current (units of $e/R_2C$)")
    ax.annotate("blockade", (0.55, 0.03), (1.45, 0.32), ha="left", va="center", fontsize=8, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    panel(ax, "Staircase, low $T$")
    save(fig, "set_curves")


def graphene_transfer():
    """Transfer curve of a back-gated graphene transistor: states on both sides of a single point."""
    mob, cg, n0, vds = 3000.0, 1.15e-8, 5.0e11, 0.010      # cm2/Vs, F/cm2 (300 nm SiO2), residual carriers 1/cm2, V
    assert abs(const.epsilon_0 * 1e-2 * 3.9 / 300e-7 - cg) < 1e-10
    vg = np.linspace(-45, 45, 600)
    n = cg * vg / Q
    i = Q * mob * np.sqrt(n0**2 + n**2) * vds * 1e6
    fig, ax = plt.subplots(figsize=(2.9, 2.0), constrained_layout=True)
    left = vg <= 0
    ax.plot(vg[left], i[left], color=HOLE)
    ax.plot(vg[~left], i[~left], color=ELECTRON)
    ax.set_ylim(0, 17)
    ax.set_xlim(-46, 46)
    ax.set_xticks([-40, -20, 0, 20, 40])
    ax.set_yticks([0, 5, 10, 15])
    ax.text(-22, 13.0, "holes", ha="center", fontsize=8)
    ax.text(22, 13.0, "electrons", ha="center", fontsize=8)
    ax.annotate("Dirac point:\nnever zero", (0, i.min()), (0, 6.6), ha="center", fontsize=8, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlabel(r"back-gate voltage $V_G-V_\mathrm{Dirac}$ (V)")
    ax.set_ylabel(r"$I_D$ at 10 mV ($\mu$A)")
    save(fig, "graphene_transfer")
    print(f"  minimum {i.min():.2f} uA, at 40 V {np.interp(40, vg, i):.1f} uA, on/off = {np.interp(40, vg, i)/i.min():.1f}, n(40 V) = {cg*40/Q:.1e} cm-2")


FIGURES = {f.__name__: f for f in (slit_profiles, resolution_map, resist_contrast, ebeam_scattering, step_coverage, dos_dimensions,
                                   filling, solar_jv, tft_curves, tft_channel, set_curves, graphene_transfer)}


def run(name):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        style()
        FIGURES[name]()
    return f"{name}\n{buf.getvalue()}"


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:] or list(FIGURES)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for text in pool.map(run, names):
            print(text, end="")
