"""Per-parameter r-factor and sigma growth of 0PA + REL5_1 against 0PA, every grid point and physical parameter.

    r_i     = |theta_0PA,i - theta_inj,i| / |theta_REL5,i - theta_inj,i|   (phases wrapped)
              r > 1: REL5_1 sits closer to the injection in that parameter
    s_i     = sigma_REL5,i / sigma_0PA,i   marginal Fisher sigma at each template's own best fit, SNR 20
              (REL5_1: the five coefficients marginalised); s > 1: REL5_1 measures the parameter worse
    -> plots/tables/r_sigma.md       both tables, copy-ready, with median and count rows
       plots/fit/r_table.png         r as a point x parameter table
       plots/extra_dof/sigma_table.png  s as a point x parameter table

Run (from the grid folder):  python make_plots.py [--case CASE]
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, TwoSlopeNorm

from .common import DIV, FITS_NOTE, FORM, LABEL, headline, PRIOR_NOTE, PRIOR_POINTS, SEQ, SURFACE, TEXT, TEXT_2, ink_on, out_file, fit_tag, save
from .data import PHYS, load_points


def r_factor(p, n):
    return abs(p["fits"]["0pa"]["bias"][n]) / abs(p["fits"]["rel5"]["bias"][n])


def sigma_growth(p, n):
    return p["fits"]["rel5"]["sigma"][n] / p["fits"]["0pa"]["sigma"][n]


def matrix(pts, fn):
    return np.array([[fn(p, n) for n in PHYS] for p in pts])


def row_label(p):
    tag = fit_tag(p['idx'])
    return f"idx{p['idx']}  a={p['a']:+.1f} e0={p['e0']:.1f}" + (f"  [{tag}]" if tag else "")


def table_figure(pts, M, cmap, norm, title, cbar, notes=()):
    fig, ax = plt.subplots(figsize=(12, 13), layout="constrained", facecolor=SURFACE)
    im = ax.imshow(np.log10(M), cmap=cmap, norm=norm, aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, f"{v:.3g}", ha="center", va="center", fontsize=7.5,
                color=ink_on(cmap(norm(np.log10(v)))))
    ax.set_xticks(range(len(PHYS)), [LABEL[n] for n in PHYS])
    ax.set_yticks(range(len(pts)), [row_label(p) for p in pts], fontsize=8)
    ax.xaxis.tick_top()
    ax.tick_params(colors=TEXT_2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(PHYS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(pts)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    headline(fig, title, *notes, FITS_NOTE)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(cbar, color=TEXT_2)
    cb.outline.set_visible(False)
    return fig


def markdown(pts, M, title, count_label, count_fn):
    lines = [f"### {title}", "", "| point | a | e0 | " + " | ".join(PHYS) + " |",
             "|---|---|---|" + "---|" * len(PHYS)]
    lines += [f"| idx{p['idx']}{' (' + fit_tag(p['idx']) + ')' if fit_tag(p['idx']) else ''} | {p['a']:+.1f} | {p['e0']:.1f} | " + " | ".join(f"{v:.3g}" for v in row) + " |"
              for p, row in zip(pts, M)]
    lines.append("| median | | | " + " | ".join(f"{v:.3g}" for v in np.median(M, axis=0)) + " |")
    lines.append(f"| {count_label} | | | " + " | ".join(str(int(count_fn(M[:, j]))) for j in range(len(PHYS))) + " |")
    if PRIOR_POINTS:
        lines += ["", PRIOR_NOTE]
    return lines


def main():
    pts = load_points()
    R, S = matrix(pts, r_factor), matrix(pts, sigma_growth)
    lim = np.abs(np.log10(R)).max()
    save(table_figure(pts, R, DIV.reversed(), TwoSlopeNorm(0.0, -lim, lim),
                      f"Per-parameter r of the {FORM} fit against the 0PA fit, every grid point",
                      "log10 r  (> 0, blue: closer than 0PA)",
                      (f"r = |θ_0PA − θ_inj| / |θ_{FORM} − θ_inj| per physical parameter (columns), phases wrapped.",
                       f"r > 1 (blue): the {FORM} best fit is closer to the injection than the 0PA best fit; < 1 (red): "
                       "further.",
                       "Rows: grid points, idx = 5 × e0 index + a index. Cells give r, colour log10 r.")),
         "fit", "r_table.png")
    save(table_figure(pts, S, SEQ, Normalize(0, np.log10(S.max())),
                      f"Fisher σ of the {FORM} template over that of 0PA, every grid point",
                      "log10 σ ratio  (> 0: measured worse than with 0PA)",
                      (f"σ_{FORM} / σ_0PA per physical parameter (columns): marginal Fisher σ of each template at its "
                       "own best fit,",
                       f"SNR 20, every other parameter marginalised (the {FORM} coefficients included).",
                       "> 1: the extra coefficients make the parameter worse measured. Cells give the ratio, colour "
                       "log10.")), "extra_dof", "sigma_table.png")
    text = "\n".join(
        markdown(pts, R, f"r = |θ_0PA − θ_inj| / |θ_{FORM} − θ_inj|  (r > 1: {FORM} closer)", "r > 1 (of 25)",
                 lambda c: (c > 1).sum())
        + [""] + markdown(pts, S, f"σ_{FORM} / σ_0PA  (marginal, SNR 20)", "σ ratio > 1 (of 25)",
                          lambda c: (c > 1).sum())) + "\n"
    out = out_file("tables", "r_sigma.md")
    out.write_text(text)
    print(text)
    print(f"-> {out}")

