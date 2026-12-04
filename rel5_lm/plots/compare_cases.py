"""The REL5_1 cases of config.COMPARE_CASES side by side on the (a, e0) grid, each at its own Fisher; for a prior
fit Gamma = data Fisher + prior F (fisher_at_best.py). EMRI: free vs "combined"; IMRI: free, prior, prior_2.

    r_cases.png          r = |b_0PA| / |b_case| per intrinsic parameter and the worst of the five (r > 1, blue: closer)
    critical_snr.png     rho_crit nD and 1D at 90% CL (as plot_critical_snr.py), 0PA and PN for reference
    bias_mismatch.png    max 1D |b|/sigma over the intrinsic five, and 1 - O
    sigma_vs_free.png    sigma_case / sigma_free per intrinsic parameter (1 where a combined case keeps the free fit)
    sigma_prior_term.png sigma (data + prior) / sigma (data only) at the same fit: what the prior term itself adds
    sigma_medians.png    median sigma / sigma_0PA over the 25 points, every parameter, per case
    compare_cases.md     the medians and counts behind them
-> plots_compare/

Run (from the grid folder):  python make_plots.py --compare
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm
from scipy import stats

from ..cases import COMBINED_PRIOR
from .common import BETTER, DIV, LABEL, PRIOR_NOTE, SEQ, TEXT_2, heat, prior_cells
from .data import CASE_LABEL, DEV, PHYS, C, grid, load_points

OUT = C.HERE / "plots_compare"
CASES = tuple(C.COMPARE_CASES)
INTRINSIC = PHYS[:5]
SNR0, CL = 20.0, 0.90
CASE_COLOR = dict(zip(CASES, ("#1b9e77", "#d95f02", "#7570b3")))   # fixed categorical order
SHOW = {c: C.CASE_TITLE.get(c, c) for c in CASES}                     # panel titles


# --- per-point quantities ---------------------------------------------------------
def r_param(p, n):
    return abs(p["fits"]["0pa"]["bias"][n]) / abs(p["fits"]["rel5"]["bias"][n])


def r_worst(p):
    return min(r_param(p, n) for n in INTRINSIC)


def crit_nd(f):
    return f["rho_crit"][CL]


def crit_1d(f):
    return SNR0 * stats.norm.ppf(0.5 + CL / 2) / f["max1d"][0]


def marks(case):
    """Grid cells to outline in a panel of this case: the prior points of "combined"."""
    return prior_cells(COMBINED_PRIOR) if case == "combined" else ()


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    if "combined" in CASES:
        fig.text(0.01, -0.01, PRIOR_NOTE, ha="left", va="top", fontsize=10, color=TEXT_2)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {OUT / name}")


def fmt(v):
    return f"{v:.2g}"


def log_heat(ax, fig, g, cmap, lim, title, cbar, marked=()):
    heat(ax, fig, np.clip(np.log10(g), -lim, lim), np.vectorize(fmt)(g), cmap,
         TwoSlopeNorm(0.0, -lim, lim), title, cbar, marked=marked)


# --- figures ----------------------------------------------------------------------
def r_figure(P):
    cols = list(INTRINSIC) + ["worst"]
    fig, axes = plt.subplots(len(CASES), len(cols), figsize=(4.4 * len(cols), 4.0 * len(CASES)),
                             layout="constrained")
    for row, case in zip(axes, CASES):
        for ax, n in zip(row, cols):
            fn = r_worst if n == "worst" else (lambda p, n=n: r_param(p, n))
            log_heat(ax, fig, grid(P[case], fn), BETTER, 2.0, f"{SHOW[case]}: r {LABEL.get(n, n)}",
                     "log10 r (r > 1: closer)", marks(case))
    fig.suptitle("r = |θ_0PA − θ_inj| / |θ_case − θ_inj|, intrinsic parameters", x=0.01, ha="left")
    return fig


def crit_figure(P):
    refs = [("0PA", P["free"], "0pa"), ("0PA + PN", P["free"], "pn")]
    cols = refs + [(c, P[c], "rel5") for c in CASES]          # (name, points, template); the case names mark
    fig, axes = plt.subplots(2, len(cols), figsize=(4.6 * len(cols), 8.2), layout="constrained")
    for row, (kind, fn) in zip(axes, (("nD", crit_nd), ("1D", crit_1d))):
        maps = [grid(pts, lambda p, t=t: fn(p["fits"][t])) for _, pts, t in cols]
        norm = LogNorm(min(m.min() for m in maps), max(m.max() for m in maps))
        for ax, (name, _, _), g in zip(row, cols, maps):
            heat(ax, fig, g, np.vectorize(fmt)(g), SEQ, norm, f"ρ_crit {kind} {int(CL * 100)}%: {SHOW.get(name, name)}", "ρ_crit",
                 marked=marks(name))
    fig.suptitle("Critical SNR (prior cases: data + prior Fisher)", x=0.01, ha="left")
    return fig


def bias_mismatch_figure(P):
    fig, axes = plt.subplots(2, len(CASES), figsize=(5.2 * len(CASES), 8.2), layout="constrained")
    rows = (("max 1D |b|/σ", lambda p: p["fits"]["rel5"]["max1d"][0]),
            ("1 − O", lambda p: p["fits"]["rel5"]["mismatch"]))
    for row, (what, fn) in zip(axes, rows):
        maps = [grid(P[c], fn) for c in CASES]
        norm = LogNorm(min(m.min() for m in maps), max(m.max() for m in maps))
        for ax, case, g in zip(row, CASES, maps):
            labels = (np.vectorize(fmt)(g) if what == "1 − O" else
                      grid_labels(P[case], lambda p: f"{LABEL[p['fits']['rel5']['max1d'][1]]}\n{fmt(fn(p))}"))
            heat(ax, fig, g, labels, SEQ, norm, f"{SHOW[case]}: {what}", what, marked=marks(case))
    return fig


def grid_labels(pts, text):
    g = np.full((5, 5), "", dtype=object)
    for p in pts:
        g[[0.1, 0.2, 0.3, 0.4, 0.5].index(p["e0"]), [-0.9, -0.5, 0.0, 0.5, 0.9].index(p["a"])] = text(p)
    return g


def sigma_ratio_figure(P, title, ratio, cases):
    fig, axes = plt.subplots(len(cases), len(INTRINSIC), figsize=(4.4 * len(INTRINSIC), 4.0 * len(cases)),
                             layout="constrained", squeeze=False)
    for row, case in zip(axes, cases):
        for ax, n in zip(row, INTRINSIC):
            g = grid(P[case], lambda p, n=n, case=case: ratio(P, case, p, n))
            log_heat(ax, fig, g, DIV, 1.0, f"{SHOW[case]}: σ ratio {LABEL[n]}", "log10 σ ratio", marks(case))
    fig.suptitle(title, x=0.01, ha="left")
    return fig


def by_idx(P, case, p):
    return P[case][[q["idx"] for q in P[case]].index(p["idx"])]


def vs_free(P, case, p, n):
    return p["fits"]["rel5"]["sigma"][n] / by_idx(P, "free", p)["fits"]["rel5"]["sigma"][n]


def prior_term(P, case, p, n):
    f = p["fits"]["rel5"]
    return f["sigma"][n] / f["sigma_data"][n]


def sigma_medians(P):
    names = PHYS + DEV
    return {case: [np.median([p["fits"]["rel5"]["sigma"][n] / p["fits"]["0pa"]["sigma"][n]
                              if n in PHYS else p["fits"]["rel5"]["sigma"][n] for p in P[case]])
                   for n in names] for case in CASES}, names


def sigma_median_figure(P):
    med, names = sigma_medians(P)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), layout="constrained",
                             gridspec_kw={"width_ratios": [len(PHYS), len(DEV)]})
    for ax, sel, ylab in ((axes[0], PHYS, "median σ / σ_0PA"), (axes[1], DEV, "median σ (coefficient)")):
        x = np.arange(len(sel))
        for k, case in enumerate(CASES):
            v = [med[case][names.index(n)] for n in sel]
            ax.bar(x + (k - (len(CASES) - 1) / 2) * 0.27, v, 0.25, color=CASE_COLOR[case],
                   label=CASE_LABEL[case] + (" (no prior)" if case == "free" else ""))
        ax.set_yscale("log")
        ax.set_xticks(x, [LABEL[n] for n in sel])
        ax.set_ylabel(ylab, color=TEXT_2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axhline(1.0, color=TEXT_2, lw=0.8)
    axes[0].legend(frameon=False)
    fig.suptitle("Marginal σ at SNR 20, median over the 25 points", x=0.01, ha="left")
    return fig


# --- table --------------------------------------------------------------------------
def table(P):
    med, names = sigma_medians(P)
    head = ["| quantity | " + " | ".join(CASES) + " |", "|---" * (1 + len(CASES)) + "|"]
    rows = []
    for n in INTRINSIC:
        rows.append(f"| median r {n} (r ≥ 1 count) | " + " | ".join(
            f"{np.median([r_param(p, n) for p in P[c]]):.2f} ({sum(r_param(p, n) >= 1 for p in P[c])})"
            for c in CASES) + " |")
    rows.append("| median worst r | " + " | ".join(f"{np.median([r_worst(p) for p in P[c]]):.2f}"
                                                  for c in CASES) + " |")
    rows.append("| points with all five r ≥ 1 | " + " | ".join(f"{sum(r_worst(p) >= 1 for p in P[c])}/{len(P[c])}"
                                                              for c in CASES) + " |")
    for kind, fn in (("nD", crit_nd), ("1D", crit_1d)):
        rows.append(f"| ρ_crit {kind} 90%: median (min) | " + " | ".join(
            f"{np.median([fn(p['fits']['rel5']) for p in P[c]]):.3g} ({min(fn(p['fits']['rel5']) for p in P[c]):.3g})"
            for c in CASES) + " |")
    rows.append("| max 1D |b|/σ: median (max) | " + " | ".join(
        f"{np.median([p['fits']['rel5']['max1d'][0] for p in P[c]]):.3g} "
        f"({max(p['fits']['rel5']['max1d'][0] for p in P[c]):.3g})" for c in CASES) + " |")
    rows.append("| 1 − O: median | " + " | ".join(f"{np.median([p['fits']['rel5']['mismatch'] for p in P[c]]):.2e}"
                                                 for c in CASES) + " |")
    for n in PHYS + DEV:
        what = "σ/σ_0PA" if n in PHYS else "σ"
        rows.append(f"| median {what} {n} | " + " | ".join(f"{med[c][names.index(n)]:.3g}" for c in CASES) + " |")
    for n in INTRINSIC:
        rows.append(f"| median σ(data+prior)/σ(data) {n} | " + " | ".join(
            f"{np.median([prior_term(P, c, p, n) for p in P[c]]):.3g}" for c in CASES) + " |")
    return "\n".join(head + rows) + "\n"


def main():
    P = {case: load_points(case) for case in CASES}
    save(r_figure(P), "r_cases.png")
    save(crit_figure(P), "critical_snr.png")
    save(bias_mismatch_figure(P), "bias_mismatch.png")
    save(sigma_ratio_figure(P, "σ_case / σ_free (marginal, SNR 20; blue: tighter than free)", vs_free,
                            CASES[1:]), "sigma_vs_free.png")
    save(sigma_ratio_figure(P, "σ(data + prior Fisher) / σ(data Fisher only), same best fit", prior_term,
                            CASES[1:]), "sigma_prior_term.png")
    save(sigma_median_figure(P), "sigma_medians.png")
    text = table(P)
    (OUT / "compare_cases.md").write_text(text)
    print(text)

