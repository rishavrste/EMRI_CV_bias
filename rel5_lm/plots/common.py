"""Shared styling and output paths for the 0PA / 0PA + PN / 0PA + REL5_1 grid plots
(palette and grid layout as EMRI_1PA_PN_DEV/plot_codes/common.py)."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from ..cases import CASE, COMBINED_ARM_CASE, COMBINED_PRIOR, case_suffix
from .data import A_VALUES, BASE, BASE_LABEL, C, CASE_LABEL, E_VALUES, REFS, SIGNAL

PLOT_DIR = C.HERE / f"plots{case_suffix(CASE)}"           # in the grid folder
TITLE = C.PLOT_TITLE
# the deviation form in titles and labels: config.FORM_NAME / FORM_EQ, default REL5_1
FORM = getattr(C, "FORM_NAME", "REL5_1")
FORM_EQ = getattr(C, "FORM_EQ", f"X += η X_{BASE_LABEL} (c_X v + K v⁴),  v = p^-1/2")
NDEV = len(C.DEV_SLOTS)                                    # extra coefficients of the deviation template
# which fits every figure compares (printed under each title)
FITS_NOTE = (f"Fits: best fits to the noise-free {SIGNAL} signal at each grid point (T = {C.T_FULL} yr, SNR 20). "
             f"{CASE_LABEL[CASE]} = the {FORM} LM fit (case {CASE}); "
             + getattr(C, "REF_NOTE", f"{BASE_LABEL} and {BASE_LABEL} + PN (+ C_p, C_e) = the LM fits of "
                                      f"{C.OLD_BEST_FITS.parts[-3]}.") + " b = best fit − injection.")
LABEL = {"m1": "m1", "m2": "m2", "a": "a", "p0": "p0", "e0": "e0", "qS": "qS", "phiS": "φS",
         "Phi_phi0": "Φφ0", "Phi_r0": "Φr0", "c_p": "c_p", "c_e": "c_e", "c_Omphi": "c_Ωφ",
         "c_Omr": "c_Ωr", "K": "K", "C_p": "C_p", "C_e": "C_e", "chi2": "χ2"}
COLOR = {BASE: "#2a78d6", "pn": "#eb6834", "rel5": "#1b9e77"}   # validated categorical order
TEXT, TEXT_2, SURFACE, MID, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#f0efec", "#e4e3df"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUES)
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#104281", "#3987e5", "#9ec5f4", MID,
                                                         "#f2a9a8", "#e34948", "#a32a29"])
BETTER = DIV.reversed()   # r and gain maps: > 1 (REL5_1 better than the reference) is blue

# "combined" case: every REL5_1 cell / point label says which fit it is: the prior fit (outlined cell, tagged
# COMBINED_ARM_CASE) at the COMBINED_PRIOR points, "free" at the rest; every saved figure gets PRIOR_NOTE as a footnote.
PRIOR_POINTS = COMBINED_PRIOR if CASE == "combined" else ()
FREE_POINTS = tuple(p for p in C.POINTS if p not in COMBINED_PRIOR)
PRIOR_NOTE = (f"Combined REL5_1: {COMBINED_ARM_CASE} fit ({C.PRIOR_TEXT.get(COMBINED_ARM_CASE, '')}) at "
              f"{len(COMBINED_PRIOR)} points, idx{', '.join(COMBINED_PRIOR)} (outlined, tagged {COMBINED_ARM_CASE}); "
              f"free fit at the other {len(FREE_POINTS)}, idx{', '.join(FREE_POINTS)} (tagged free).")


def prior_cells(points=PRIOR_POINTS):
    """(row, column) grid cells of the given points: row = e0 index, column = a index (idx = 5 e0_index + a_index)."""
    return [(int(i) // len(A_VALUES), int(i) % len(A_VALUES)) for i in points]


def fit_tag(idx, points=PRIOR_POINTS):
    """Which REL5_1 fit a point uses in the combined case ("" outside it)."""
    if not points:
        return ""
    return COMBINED_ARM_CASE if str(idx) in points else "free"


def mark_cells(ax, cells):
    """Tag every grid cell of a combined panel: the cells given are the prior fit (outlined), the others free."""
    if not cells:
        return
    for y in range(len(E_VALUES)):
        for x in range(len(A_VALUES)):
            prior = (y, x) in cells
            if prior:
                ax.add_patch(Rectangle((x - 0.47, y - 0.47), 0.94, 0.94, fill=False, ec=TEXT, lw=2.2, zorder=3))
            ax.text(x - 0.44, y + 0.44, COMBINED_ARM_CASE if prior else "free", ha="left", va="top", fontsize=6,
                    fontweight="bold" if prior else "normal", color=TEXT if prior else TEXT_2,
                    bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none", alpha=0.85), zorder=4)


def headline(fig, title, *lines):
    """Figure title; the lines (what is plotted, how to read it) go under the figure as a caption (save())."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.caption_lines = list(lines)


def out_file(*parts):
    path = PLOT_DIR.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def ink_on(rgba):
    lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
    return "white" if lum < 0.5 else TEXT


def style_axes(ax, title):
    ax.set_xticks(range(len(A_VALUES)), [f"{a:+.1f}" if a else "0" for a in A_VALUES])
    ax.set_yticks(range(len(E_VALUES)), [f"{e:.1f}" for e in E_VALUES])
    ax.set_xlabel("a (spin)", color=TEXT_2)
    ax.set_ylabel("e0", color=TEXT_2)
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.tick_params(colors=TEXT_2, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(A_VALUES)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(E_VALUES)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_facecolor(SURFACE)


def heat(ax, fig, values, labels, cmap, norm, title, cbar_label, fontsize=8, marked=None):
    """Grid heat map with a text label per cell and its own colour bar. marked: grid cells to outline (default: the
    prior points of the "combined" case; pass () for a panel that does not show REL5_1)."""
    im = ax.imshow(values, origin="lower", cmap=cmap, norm=norm, aspect="auto")
    for (y, x), text in np.ndenumerate(labels):
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
                color=ink_on(cmap(norm(values[y, x]))))
    style_axes(ax, title)
    mark_cells(ax, prior_cells() if marked is None else marked)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_label, color=TEXT_2)
    cb.outline.set_visible(False)
    return im


def save(fig, *parts, dpi=150):
    out = out_file(*parts)
    lines = getattr(fig, "caption_lines", []) + ([PRIOR_NOTE] if PRIOR_POINTS else [])
    if lines:
        fig.text(0.01, -0.01, "\n".join(lines), ha="left", va="top", fontsize=10, color=TEXT_2, wrap=False)
    fig.savefig(out, dpi=dpi, facecolor=SURFACE, bbox_inches="tight")
    print(f"-> {out}")
