"""Split violins zoomed per spin group: one panel per a, each with its own y range.

The shared rel5_lm violins put all 25 points on one y axis, so the a = +0.9 points (small sigma) and the a < 0 points
(large sigma) cannot both be read. Here each spin group gets its own panel, with y covering every half-violin of
that group (|b| + 4 sigma, both halves) and both bias bars. Halves and colours are those of rel5_lm/plots/violins.py:
left 0PA, right the REL4_1 case.
    -> <plot folder>/bias_1D/violin_grid.png                 all parameters (rows) x spins (columns)
       <plot folder>/bias_1D/per_param/violin_{param}.png    one file per fitted parameter
These replace the shared-y-axis files of rel5_lm violins (run after it); its zoom/ files are kept.

Called by prior*/make_prior_plots.py after the config redirect (needs rel5_lm.plots importable for that case).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from rel5_lm.plots import violins as V
from rel5_lm.plots.common import COLOR, FITS_NOTE, FORM, GRID, LABEL, SURFACE, TEXT, TEXT_2, headline, save
from rel5_lm.plots.data import A_VALUES, DEV, E_VALUES, PHYS, TAGS, load_points


def panel_limit(group, name):
    """Half-range covering every half-violin (|b| + N_SIGMA sigma) of this spin group."""
    reach = [abs(p["fits"][tag]["bias"][name]) + V.N_SIGMA * p["fits"][tag]["sigma"][name]
             for p in group for tag, _ in V.HALVES if name in p["fits"][tag]["bias"]]
    return 1.1 * max(reach)


def spin_panel(ax, group, name, a):
    xs = np.arange(len(group), dtype=float)
    for p, x in zip(group, xs):
        for tag, side in V.HALVES:
            f = p["fits"][tag]
            if name in f["bias"]:
                V.half_violin(ax, x, f["bias"][name], f["sigma"][name], COLOR[tag], side)
    lim = panel_limit(group, name)
    lo = 0.0 if name in DEV and all(p["fits"]["rel5"]["bias"][name] - V.N_SIGMA * p["fits"]["rel5"]["sigma"][name] > 0
                                    for p in group) else -lim
    ax.set_ylim(lo, lim)
    ax.axhline(0, color=TEXT_2, lw=0.8, zorder=0)
    ax.set_xticks(xs, [f"{p['e0']:.1f}\nidx{p['idx']}" for p in group], fontsize=8)
    ax.set_xlim(-0.8, len(group) - 0.2)
    ax.set_xlabel("e0", color=TEXT_2, fontsize=8, labelpad=1)
    ax.set_title(f"a = {a:+.1f}" if a else "a = 0", color=TEXT, fontsize=11)
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def figure(pts, name):
    fig, axes = plt.subplots(1, len(A_VALUES), figsize=(22, 4.8), facecolor=SURFACE, layout="constrained")
    for ax, a in zip(axes, A_VALUES):
        group = sorted((p for p in pts if p["a"] == a), key=lambda p: p["e0"])
        spin_panel(ax, group, name, a)
    axes[0].set_ylabel(f"{LABEL[name]}_best" if name in DEV else f"{LABEL[name]}_best − {LABEL[name]}_inj",
                       color=TEXT_2)
    handles = [Patch(facecolor=COLOR[t], edgecolor=COLOR[t], alpha=0.5,
                     label=f"{TAGS[t]} ({'left' if side < 0 else 'right'})") for t, side in V.HALVES]
    axes[-1].legend(handles=handles, loc="upper right", frameon=False, fontsize=8)
    headline(fig, f"1D bias of {LABEL[name]}, zoomed per spin group: 0PA vs {TAGS['rel5']}",
             "Each panel has its own y range (every half-violin of that spin group, ±4σ, and both bias bars). "
             f"Half-violin = N(b, σ²), b = best fit − injection (bar), σ marginal at SNR 20; left 0PA, right {FORM}.",
             FITS_NOTE)
    return fig


def grid_figure(pts):
    """All fitted parameters in one figure: one row per parameter, one column per spin, each panel its own y range."""
    names = PHYS + DEV
    fig, axes = plt.subplots(len(names), len(A_VALUES), figsize=(22, 3.3 * len(names)), facecolor=SURFACE,
                             layout="constrained")
    for row, name in zip(axes, names):
        for ax, a in zip(row, A_VALUES):
            group = sorted((p for p in pts if p["a"] == a), key=lambda p: p["e0"])
            spin_panel(ax, group, name, a)
        row[0].set_ylabel(f"{LABEL[name]}_best" if name in DEV else f"{LABEL[name]}_best − {LABEL[name]}_inj",
                          color=TEXT_2)
    handles = [Patch(facecolor=COLOR[t], edgecolor=COLOR[t], alpha=0.5,
                     label=f"{TAGS[t]} ({'left' if side < 0 else 'right'})") for t, side in V.HALVES]
    axes[0, -1].legend(handles=handles, loc="upper right", frameon=False, fontsize=8)
    headline(fig, f"1D bias of every fitted parameter, one y range per spin group: 0PA vs {TAGS['rel5']}",
             "Rows: parameters; columns: spin a; each panel its own y range (±4σ of every half-violin, both bias bars). "
             f"Half-violin = N(b, σ²), b = best fit − injection (bar), σ marginal at SNR 20; left 0PA, right {FORM}.",
             FITS_NOTE)
    return fig


def main():
    pts = load_points()
    save(grid_figure(pts), "bias_1D", "violin_grid.png", dpi=90)
    plt.close("all")
    for name in PHYS + DEV:
        fig = figure(pts, name)
        save(fig, "bias_1D", "per_param", f"violin_{name}.png", dpi=140)
        plt.close(fig)
