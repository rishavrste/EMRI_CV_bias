"""What the extra degrees of freedom do: 0PA (+0), 0PA + PN (+2: C_p, C_e), 0PA + deviation (+len(DEV_SLOTS)).

    extra_dof/sigma_bias.png   per intrinsic parameter (rows), on the (a, e0) grid:
                               sigma_tmpl / sigma_0PA (marginal, own Fisher)  and  |b_0PA| / |b_tmpl|,
                               for PN and REL5_1 -- rho_crit rises if the bias falls OR sigma grows
    extra_dof/conditioning.png Jacobi-rescaled condition number of each Fisher, and the REL5_1 correlations
                               of c_p with m1, m2, p0 and of c_Omphi with c_Omr
    extra_dof/summary.png      medians over the grid of the sigma and bias ratios, per parameter and template
-> EMRI_REL5_LM/plots{_case}/

Run (from the grid folder):  python make_plots.py [--case CASE]
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm

import config as C
from .common import (BETTER, COLOR, DIV, FITS_NOTE, FORM, GRID, LABEL, NDEV as N_FORM, SEQ, SURFACE, TEXT, TEXT_2,
                     headline, heat, save)
from .data import BASE, BASE_LABEL, MS, OTHERS, PHYS, TAGS, fisher_json, grid, load_points

INTRINSIC = PHYS[:5]
NDEV = {BASE: 0, "pn": 2, "rel5": N_FORM}               # extra coefficients over the base reference
SHOWN = OTHERS + ("rel5",)                              # templates compared with the base reference
CORR = tuple(getattr(C, "CORR_PLOT_PAIRS", (("c_p", "m1"), ("c_p", "m2"), ("c_p", "p0"), ("c_Omphi", "c_Omr"))))


def sigma_ratio(p, t, n):
    return p["fits"][t]["sigma"][n] / p["fits"][BASE]["sigma"][n]


def bias_ratio(p, t, n):
    return abs(p["fits"][BASE]["bias"][n]) / abs(p["fits"][t]["bias"][n])


def log_panel(ax, fig, g, title, label, cmap, marked=None):
    lim = max(np.abs(np.log10(g)).max(), 0.5)
    heat(ax, fig, np.log10(g), np.vectorize(lambda v: f"{v:.2g}")(g), cmap, TwoSlopeNorm(0.0, -lim, lim),
         title, label, fontsize=7, marked=marked)


def sigma_bias_figure(pts):
    # colour: blue = better than 0PA in both kinds of panel (smaller σ, or smaller |bias|)
    cols = ([(t, sigma_ratio, f"σ / σ_{BASE_LABEL}", BETTER.reversed()) for t in SHOWN]
            + [(t, bias_ratio, f"r = |b_{BASE_LABEL}| / |b|", BETTER) for t in SHOWN])
    fig, axes = plt.subplots(len(INTRINSIC), len(cols), figsize=(5.75 * len(cols), 4.3 * len(INTRINSIC)),
                             layout="constrained")
    for row, n in zip(axes, INTRINSIC):
        for ax, (t, fn, what, cmap) in zip(row, cols):
            log_panel(ax, fig, grid(pts, lambda p: fn(p, t, n)),
                      f"{LABEL[n]}: {what}, {TAGS[t]} (+{NDEV[t]})", "log10 ratio", cmap, None if t == "rel5" else ())
    half = "column" if len(SHOWN) == 1 else f"{len(SHOWN)} columns"
    headline(fig, f"What the extra coefficients cost (σ, left {half}) and buy (bias, right {half}), per intrinsic "
                  "parameter (rows)",
             f"σ / σ_{BASE_LABEL}: marginal Fisher σ of the template over that of {BASE_LABEL}, each at its own best fit (SNR 20, every "
             "other parameter marginalised). > 1 (red): the extra coefficients make the parameter worse measured.",
             f"r = |b_{BASE_LABEL}| / |b|: > 1 (blue): the template's best fit is closer to the injection than the {BASE_LABEL} fit; "
             f"< 1 (red): further. Blue is better than {BASE_LABEL} in every panel.",
             "ρ_crit rises if |b| falls or if σ grows, so only the r columns say whether the fit itself moved toward "
             f"the injection. (+n): number of extra coefficients over {BASE_LABEL}.",
             FITS_NOTE)
    return fig


def condition(t, point):
    return float(np.linalg.cond(MS.jacobi(np.asarray(fisher_json(t, point)["fisher"]))[0]))


def correlation(point, a, b):
    d = fisher_json("rel5", point)
    S, names = MS.covariance(np.asarray(d["fisher"])), d["names"]
    i, j = names.index(a), names.index(b)
    return S[i, j] / np.sqrt(abs(S[i, i] * S[j, j]))


def conditioning_figure(pts):
    fig, axes = plt.subplots(2, 4, figsize=(23, 9.5), layout="constrained")
    conds = {t: grid(pts, lambda p, t=t: condition(t, str(p["idx"]))) for t in TAGS}
    norm = LogNorm(min(c.min() for c in conds.values()), max(c.max() for c in conds.values()))
    for ax, (t, name) in zip(axes[0], TAGS.items()):
        heat(ax, fig, conds[t], np.vectorize(lambda v: f"{v:.1e}")(conds[t]), SEQ, norm,
             f"cond(Γ), {name} (+{NDEV[t]})", "condition number", fontsize=7, marked=None if t == "rel5" else ())
    for ax in axes[0, len(TAGS):]:
        ax.axis("off")
    for ax, (a, b) in zip(axes[1], CORR):
        g = grid(pts, lambda p: correlation(str(p["idx"]), a, b))
        heat(ax, fig, g, np.vectorize(lambda v: f"{v:+.3f}")(g), DIV, Normalize(-1, 1),
             f"corr({LABEL[a]}, {LABEL[b]}), {FORM}", "correlation", fontsize=7)
    headline(fig, f"How degenerate the Fishers are, and which {FORM} parameters trade off against each other",
             "Top: condition number of the Fisher Γ after Jacobi rescaling (unit diagonal) = largest / smallest "
             "eigenvalue. Double precision holds 16 digits, so 1e13 leaves about 3 in Γ⁻¹ (σ, bias / σ).",
             f"Bottom: correlation of two parameters from the {FORM} covariance Γ⁻¹ at the best fit, all other "
             "parameters marginalised; ±1 = fully degenerate (one can move to compensate the other).",
             FITS_NOTE)
    return fig


def summary_figure(pts):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained")
    x = np.arange(len(INTRINSIC))
    for ax, (fn, what) in zip(axes, ((sigma_ratio, f"σ / σ_{BASE_LABEL}  (> 1: measured worse than with {BASE_LABEL})"),
                                     (bias_ratio, f"r = |b_{BASE_LABEL}| / |b|  (> 1: closer to the injection than {BASE_LABEL})"))):
        w = 0.76 / len(SHOWN)                           # bar width: the templates side by side per parameter
        for k, t in enumerate(SHOWN):
            xk = x + (k - (len(SHOWN) - 1) / 2) * w
            med = [np.median([fn(p, t, n) for p in pts]) for n in INTRINSIC]
            ax.bar(xk, med, 0.95 * w, color=COLOR[t], label=f"{TAGS[t]} (+{NDEV[t]})")
            for xi, v in zip(xk, med):
                ax.text(xi, v * 1.15, f"{v:.2g}", ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_yscale("log")
        ax.axhline(1, color=TEXT_2, lw=0.8)
        ax.set_xticks(x, [LABEL[n] for n in INTRINSIC])
        ax.set_title("median over the 25 points of " + what, loc="left", color=TEXT, fontsize=10.5)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * 3)                                  # room for the value labels
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(loc="upper left", frameon=False, fontsize=9.5)
    headline(fig, "Median effect of the extra coefficients on the intrinsic parameters",
             f"Left: marginal Fisher σ of the template over that of {BASE_LABEL} (SNR 20). Right: r = |b_{BASE_LABEL}| / |b|, b = best fit "
             "− injection; the horizontal line marks 1 (no change). Log scale; bars labelled with the median.",
             FITS_NOTE)
    return fig


def main():
    pts = load_points()
    save(sigma_bias_figure(pts), "extra_dof", "sigma_bias.png", dpi=120)
    save(conditioning_figure(pts), "extra_dof", "conditioning.png")
    save(summary_figure(pts), "extra_dof", "summary.png")

