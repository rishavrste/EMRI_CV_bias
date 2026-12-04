"""Fit maps on the (a, e0) grid.

    fit/mismatch.png      1 - O of 0PA, 0PA + PN, 0PA + REL5_1 (shared log scale), and the REL5_1 gain
                          (1 - O_ref) / (1 - O_REL5) over 0PA and over PN
    fit/coefficients.png  the five REL5_1 coefficients at the best fit (diverging around 0)
    fit/r_factor.png      r = |b_ref| / |b_REL5| per physical parameter (r > 1: REL5_1 closer, as
                          r_sigma_table.py): worst (min) and best (max) over the nine, and how many of the nine
                          (and of the five intrinsic) have r > 1, ref = 0PA and PN
-> EMRI_REL5_LM/plots{_case}/

Run (from the grid folder):  python make_plots.py [--case CASE]
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize, SymLogNorm, TwoSlopeNorm

from .common import BETTER, DIV, FITS_NOTE, FORM, FORM_EQ, LABEL, SEQ, TITLE, headline, heat, save
from .data import BASE_LABEL, DEV, PHYS, R_EXCLUDE, R_PHYS, REFS, SIGNAL, TAGS, grid, load_points

INTRINSIC = PHYS[:5]
R_LOG_LIM = 2.0


def theta(p, name):
    """REL5_1 best-fit value of a coefficient (= bias, the injection has none)."""
    return p["fits"]["rel5"]["bias"][name]


def fmt(v):
    return f"{v:.2g}"


def mismatch_figure(pts):
    maps = {t: grid(pts, lambda p, t=t: p["fits"][t]["mismatch"]) for t in TAGS}
    norm = LogNorm(min(m.min() for m in maps.values()), max(m.max() for m in maps.values()))
    ncol = len(TAGS) + len(REFS)                         # the 1 − O maps, then one gain map per reference
    fig, axes = plt.subplots(1, ncol, figsize=(5.8 * ncol, 5.2), layout="constrained")
    for ax, (t, name) in zip(axes, TAGS.items()):
        heat(ax, fig, maps[t], np.vectorize(fmt)(maps[t]), SEQ, norm, f"1 − O, {name}", "1 − O",
             marked=None if t == "rel5" else ())
    for ax, ref in zip(axes[len(TAGS):], REFS):
        g = maps[ref] / maps["rel5"]
        lim = np.abs(np.log10(g)).max()
        heat(ax, fig, np.log10(g), np.vectorize(lambda v: f"{v:.3g}×")(g), BETTER,
             TwoSlopeNorm(0.0, -lim, lim), f"{FORM} gain over {TAGS[ref]}",
             f"log10 (1 − O_ref) / (1 − O_{FORM})")
    headline(fig, f"{TITLE}: how well each template matches the signal",
             f"1 − O: mismatch between the {SIGNAL} signal and the template at its best fit (O = noise-weighted overlap "
             "of the A + E channels, DC bin dropped). Smaller is a better match; one colour scale for the three maps.",
             f"Gain = (1 − O_ref) / (1 − O_{FORM}), ref = {' or '.join(REFS.values())}: > 1 (blue) means {FORM} matches the "
             "signal better than the reference, < 1 (red) worse.",
             FITS_NOTE)
    return fig


def coefficient_figure(pts):
    fig, axes = plt.subplots(1, len(DEV), figsize=(5.8 * len(DEV), 5.2), layout="constrained")
    for ax, name in zip(axes, DEV):
        g = grid(pts, lambda p, n=name: theta(p, n))
        lim = np.abs(g).max()
        heat(ax, fig, g, np.vectorize(lambda v: f"{v:+.3g}")(g), DIV,
             SymLogNorm(1.0, vmin=-lim, vmax=lim), f"{LABEL[name]} ({FORM} best fit)", LABEL[name])
    headline(fig, f"{FORM} deviation coefficients at the best fit:  {FORM_EQ}",
             f"X runs over the four evolution equations (dp/dt, de/dt, Ω_φ, Ω_r); η = m1 m2 / (m1 + m2)²; X_{BASE_LABEL} is the "
             f"template's own {BASE_LABEL} term at the same (p, e).",
             f"The {SIGNAL} signal has no deviation (all coefficients 0 = GR), so each value is also that coefficient's bias. "
             "Colour: symmetric log scale, red > 0, blue < 0, white = 0.",
             FITS_NOTE)
    return fig


def r_values(p, ref):
    b5, b0 = p["fits"]["rel5"]["bias"], p["fits"][ref]["bias"]
    return {n: abs(b0[n]) / abs(b5[n]) for n in R_PHYS}


def r_figure(pts):
    fig, axes = plt.subplots(len(REFS), 3, figsize=(19, 5.25 * len(REFS)), layout="constrained", squeeze=False)
    norm = TwoSlopeNorm(0.0, -R_LOG_LIM, R_LOG_LIM)
    nphys, phys = len(R_PHYS), ", ".join(LABEL[n] for n in R_PHYS)
    for row, ref in zip(axes, REFS):
        for ax, (fn, word) in zip(row[:2], ((min, "worst"), (max, "best"))):
            names = np.full((5, 5), "", dtype=object)
            r = grid(pts, lambda p: fn(r_values(p, ref).values()))
            for p in pts:
                rv = r_values(p, ref)
                names[[0.1, 0.2, 0.3, 0.4, 0.5].index(p["e0"]),
                      [-0.9, -0.5, 0.0, 0.5, 0.9].index(p["a"])] = LABEL[fn(rv, key=rv.get)]
            labels = np.vectorize(lambda v, n: f"{n}\n{v:.2g}")(r, names)
            heat(ax, fig, np.clip(np.log10(r), -R_LOG_LIM, R_LOG_LIM), labels, BETTER, norm,
                 f"{word} r vs {TAGS[ref]}", f"log10 r  (r > 1: {FORM} closer)")
        n9 = grid(pts, lambda p: sum(v > 1 for v in r_values(p, ref).values()))
        n5 = grid(pts, lambda p: sum(r_values(p, ref)[n] > 1 for n in INTRINSIC))
        labels = np.vectorize(lambda a, b: f"{int(b)}/5 int.\n{int(a)}/{nphys} phys.")(n9, n5)
        heat(row[2], fig, n9, labels, SEQ, Normalize(0, nphys),
             f"how many parameters have r > 1 vs {TAGS[ref]}", f"number of the {nphys} physical with r > 1")
    headline(fig, f"Per-parameter r: is the {FORM} best fit closer to the injection than the reference fit?",
             f"r_i = |θ_ref,i − θ_inj,i| / |θ_{FORM},i − θ_inj,i| for each physical parameter i ({phys}; "
             f"phases wrapped). r > 1 (blue): {FORM} closer to the injection; < 1 (red): further.",
             f"Left, worst r: the smallest r_i of the {nphys} and which parameter it is. Middle, best r: the largest "
             f"r_i. Right: how many r_i > 1, of the 5 intrinsic (int.: m1, m2, a, p0, e0) and of all {nphys} physical "
             "(phys.).",
             "Rows: reference = " + "; ".join(f"{lab} fit" for lab in REFS.values()) + ". Colour: log10 r, clipped at ±2."
             + (f" Not in r: {', '.join(R_EXCLUDE)} (held at the injection in the reference fits, r undefined)." if R_EXCLUDE else ""),
             FITS_NOTE)
    return fig


def main():
    pts = load_points()
    save(mismatch_figure(pts), "fit", "mismatch.png")
    save(coefficient_figure(pts), "fit", "coefficients.png")
    save(r_figure(pts), "fit", "r_factor.png")

