"""Critical SNR on the (a, e0) grid: 0PA, 0PA + PN, 0PA + REL5_1, each at its own Fisher (SNR0 = 20).

    nD : rho_crit = SNR0 D_CL / D,  D^2 = b^T Sigma_S^-1 b over the intrinsic (m1, m2, a, p0, e0),
         every other fitted parameter (sky, phases, deviation coefficients) marginalised; D_CL^2 = chi^2_5 at CL
    1D : rho_crit = SNR0 z_CL / max_i |b_i / sigma_i| over the same five, z_CL = Phi^-1(1/2 + CL/2)
Below rho_crit the bias is hidden at that CL. A ratio panel gives rho_crit(REL5_1) / rho_crit(ref).
    -> plots/critical_snr/snr_crit_{1D,nD}_{CL}CL.png

Run (from the grid folder):  python make_plots.py [--case CASE]
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm
from scipy import stats

from .common import BETTER, FITS_NOTE, FORM, SEQ, TITLE, headline, heat, save
from .data import REFS, TAGS, grid, load_points

SNR0 = 20.0
CLS = (0.90, 0.99)


def crit_nd(f, cl):
    return f["rho_crit"][cl]


def crit_1d(f, cl):
    return SNR0 * stats.norm.ppf(0.5 + cl / 2) / f["max1d"][0]


def figure(pts, kind, cl):
    fn = crit_nd if kind == "nD" else crit_1d
    maps = {t: grid(pts, lambda p, t=t: fn(p["fits"][t], cl)) for t in TAGS}
    norm = LogNorm(min(m.min() for m in maps.values()), max(m.max() for m in maps.values()))
    ncol = len(TAGS) + len(REFS)                         # the rho_crit maps, then one ratio map per reference
    fig, axes = plt.subplots(1, ncol, figsize=(5.8 * ncol, 5.2), layout="constrained")
    for ax, (t, name) in zip(axes, TAGS.items()):
        heat(ax, fig, maps[t], np.vectorize(lambda v: f"{v:.3g}")(maps[t]), SEQ, norm, name, "ρ_crit",
             marked=None if t == "rel5" else ())
    for ax, ref in zip(axes[len(TAGS):], REFS):
        g = maps["rel5"] / maps[ref]
        lim = np.abs(np.log10(g)).max()
        heat(ax, fig, np.log10(g), np.vectorize(lambda v: f"{v:.3g}×")(g), BETTER, TwoSlopeNorm(0.0, -lim, lim),
             f"ρ_crit {FORM} / ρ_crit {TAGS[ref]}", "log10 ratio  (> 0: higher ρ_crit with " + FORM + ")")
    z = stats.norm.ppf(0.5 + cl / 2)
    D_cl = np.sqrt(stats.chi2.ppf(cl, 5))
    how = ([f"ρ_crit = 20 D_CL / D,  D² = bᵀ Σ⁻¹ b over b = (m1, m2, a, p0, e0) bias, Σ = that 5 × 5 block of the "
            f"template's own inverse Fisher at SNR 20 (all other parameters, coefficients included, marginalised);",
            f"D_CL = {D_cl:.3g} = sqrt of the {cl:.0%} quantile of χ² with 5 degrees of freedom."] if kind == "nD" else
           [f"ρ_crit = 20 z_CL / max_i |b_i| / σ_i over i = m1, m2, a, p0, e0 (σ_i marginal: every other parameter, "
            f"coefficients included, marginalised); z_CL = {z:.3g} (two-sided Gaussian {cl:.0%}). Coefficients never in the max."])
    headline(fig, f"{TITLE}: {kind} critical SNR at {cl:.0%} CL",
             *how,
             "ρ_crit is the SNR above which the systematic bias leaves the statistical CL region: higher is better "
             "(the template stays unbiased for louder sources). One colour scale for the three ρ_crit maps.",
             f"Ratio panels: ρ_crit({FORM}) / ρ_crit(ref) > 1 (blue): {FORM} stays unbiased to a higher SNR. A higher "
             "ρ_crit can come from a smaller bias or from a larger σ (see extra_dof/).",
             FITS_NOTE)
    return fig


def main():
    pts = load_points()
    for kind in ("nD", "1D"):
        for cl in CLS:
            save(figure(pts, kind, cl), "critical_snr", f"snr_crit_{kind}_{cl * 100:.0f}CL.png")
            plt.close("all")

