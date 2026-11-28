"""Overall r-factor: how far a template's best fit sits from the injection, relative to the 0PA best fit,
over a whole parameter set S (PHYS = all nine physical parameters, or INTRINSIC = m1, m2, a, p0, e0).

    r_geo    = geometric mean over S of r_i = |b_0PA,i| / |b_T,i|              (unit-free, no Fisher)
    r_fisher = sqrt(b_0PA^T M b_0PA) / sqrt(b_T^T M b_T),  M = (Sigma_0PA[S, S])^-1
               the 0PA Fisher metric on S with the rest marginalised (for S = PHYS, M = Gamma_0PA),
               so both templates are measured with the same yardstick
r > 1: the template's best fit is closer to the injection than the 0PA one (as r_sigma_table.py).  b = best fit - injection,
phases wrapped.  T = 0PA + PN or 0PA + REL5_1.
    -> plots/fit/overall_r.png, plots/tables/overall_r.md

Run (from the grid folder):  python make_plots.py [--case CASE]
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from .common import BETTER, FITS_NOTE, FORM, headline, heat, out_file, save
from .data import MS, PHYS, TAGS, fisher_json, grid, load_points

SETS = {"all 9 physical": PHYS, "intrinsic 5": PHYS[:5]}
TEMPLATES = ("pn", "rel5")
LOG_LIM = 2.0


def bias_vec(p, t, names):
    return np.array([p["fits"][t]["bias"][n] for n in names])


def r_geo(p, t, names):
    return float(np.exp(np.mean(np.log(np.abs(bias_vec(p, "0pa", names)) / np.abs(bias_vec(p, t, names))))))


def metric(point, names):
    d = fisher_json("0pa", point)
    k = [d["names"].index(n) for n in names]
    S = MS.covariance(np.asarray(d["fisher"]))[np.ix_(k, k)]
    return np.linalg.inv(S)


def r_fisher(p, t, names):
    M = metric(str(p["idx"]), names)
    b, b0 = bias_vec(p, t, names), bias_vec(p, "0pa", names)
    return float(np.sqrt(b0 @ M @ b0) / np.sqrt(b @ M @ b))


KINDS = {"r_geo, geometric mean": r_geo, "r_F, 0PA Fisher metric": r_fisher}


def figure(pts):
    rows = [(k, s) for k in KINDS for s in SETS]
    fig, axes = plt.subplots(len(rows), len(TEMPLATES), figsize=(12.5, 4.6 * len(rows)), layout="constrained")
    norm = TwoSlopeNorm(0.0, -LOG_LIM, LOG_LIM)
    for row, (kind, sname) in zip(axes, rows):
        for ax, t in zip(row, TEMPLATES):
            g = grid(pts, lambda p: KINDS[kind](p, t, SETS[sname]))
            heat(ax, fig, np.clip(np.log10(g), -LOG_LIM, LOG_LIM), np.vectorize(lambda v: f"{v:.2g}")(g), BETTER,
                 norm, f"{TAGS[t]} vs 0PA: {kind.split(',')[0]} over {sname}", "log10 r  (r > 1: closer than 0PA)",
                 marked=None if t == "rel5" else ())
    headline(fig, f"Overall r: one number per point for how much closer the best fit lands to the injection than "
                  f"the 0PA fit (left 0PA + PN, right {TAGS['rel5']})",
             "b_T = best fit − injection of template T (phases wrapped); r > 1 (blue): T lands closer than 0PA, "
             "< 1 (red): further. Cells give r, colour log10 r clipped at ±2.",
             "Rows 1–2, r_geo = exp( mean_i log(|b_0PA,i| / |b_T,i|) ): the geometric mean of the per-parameter r over "
             "the set; no Fisher, every parameter counts equally.",
             "Rows 3–4, r_F = sqrt(b_0PAᵀ M b_0PA) / sqrt(b_Tᵀ M b_T), M = inverse of the 0PA covariance on the set "
             "(the rest marginalised): both biases measured in 0PA σ,",
             "so the best-measured parameter combinations dominate; a small shift there outweighs a large r in "
             "poorly measured ones, which is why r_F can be < 1 where r_geo > 1.",
             "Sets: all 9 physical = m1, m2, a, p0, e0, qS, φS, Φφ0, Φr0; intrinsic 5 = m1, m2, a, p0, e0. "
             "The deviation coefficients are never included.",
             FITS_NOTE)
    return fig


def table(pts):
    cols = [(kind, s, t) for kind in KINDS for s in SETS for t in TEMPLATES]
    head = "| idx | a | e0 | " + " | ".join(f"{TAGS[t]}, {k}, {s}" for k, s, t in cols) + " |"
    lines = [head, "|---" * (3 + len(cols)) + "|"]
    vals = {c: [] for c in cols}
    for p in pts:
        cells = []
        for c in cols:
            v = KINDS[c[0]](p, c[2], SETS[c[1]])
            vals[c].append(v)
            cells.append(f"{v:.3g}")
        lines.append(f"| {p['idx']} | {p['a']:+.1f} | {p['e0']:.1f} | " + " | ".join(cells) + " |")
    lines.append("| median | | | " + " | ".join(f"{np.median(vals[c]):.3g}" for c in cols) + " |")
    lines.append("| r > 1 (of 25) | | | " + " | ".join(str(sum(v > 1 for v in vals[c])) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main():
    pts = load_points()
    save(figure(pts), "fit", "overall_r.png")
    text = table(pts)
    out = out_file("tables", "overall_r.md")
    out.write_text(text)
    print(text)
    print(f"-> {out}")

