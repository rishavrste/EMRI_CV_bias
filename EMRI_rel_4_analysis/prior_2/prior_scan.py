"""prior_2: as ../prior, but the nD test is a critical SNR of 35 at 99 % CL (first 40, then 35, at 90 %).

Idea
----
The 13-parameter REL4_1 Fisher (9 physical + c_p, c_e, c_Omphi, c_Omr) has c almost degenerate with m1, m2, p0, so
the deviation inflates the physical sigma. A prior on c removes that freedom. We add one 1D Gaussian per coefficient,
centred on the best-fit c (so the MAP does not move), with width

    sigma_prior,X = d * sigma_X,      sigma_X = marginal Fisher sigma of c_X (sqrt of (Gamma^-1)_XX, no prior)

and one shared d for all four coefficients. The posterior Fisher is Gamma + diag(0, ..., 1/sigma_prior^2), its
inverse gives the posterior covariance Sigma(d) of the 9 physical parameters. The bias b = best fit - injection is
fixed (prior centred on the fit), so as d shrinks sigma shrinks and b/sigma grows. Two tests:

    1D:  max_i |b_i| / sigma_i(d)       <= 2               (2 sigma)
    nD:  rho_crit(d) = 20 D_CL / D(d) >= 35, D^2 = b_S^T Sigma_SS(d)^-1 b_S over the intrinsic S = m1, m2, a, p0, e0,
         D_CL^2 = chi2_5(0.99)  (the 99 % nD rho_crit of the EMRI_rel_4 plots), i.e.  D^2 <= chi2_5(0.99) (20/35)^2 = 4.93

d_min is the smallest d that still passes a test (found on a log grid, refined by bisection). Reported per point:
d_min for 1D, nD and both, and the sigma shrink sigma(d_min)/sigma(no prior). If a test still passes with c fixed
(d -> 0) its d_min is None ("c can be fixed"); if it fails without a prior, d_min is inf.

log10 d_min is then fitted with a low-order polynomial in (a, e0) (idx4, a failed climb, left out; the degree is
picked by leave-one-out error), so d_min can be read at any (a, e0).

Input:  EMRI_rel_4/results/fisher_at_best_refit/fisher_idx{p}.json   (the recommended Fisher set)
Output: prior_2/results/prior_dmin.json, prior/results/prior_dmin.md, prior/plots/*.png

Run (login node, from EMRI_rel_4_analysis/prior_2):  python prior_scan.py
"""
import sys
import json
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _setup  # noqa: F401,E402  (puts EMRI_rel_4 on the path)
import config as C  # noqa: E402

# ---------------------------------------------------------------- settings
FISHER_DIR = C.OUT_ROOT / "fisher_at_best_refit"
OUT_RES = HERE / "results"
OUT_PLOT = HERE / "plots"

PHYS = C.PHYS                    # the 9 physical parameters: tested and reported
DEV = C.DEV_SLOTS                # c_p, c_e, c_Omphi, c_Omr: get the prior
POINTS = range(25)
EXCLUDE_FROM_FIT = {4}           # idx4: failed climb (c_e 203, frequency coefficients ~ 0)

LIMIT_1D = 2.0                               # |b_i| / sigma_i
INTR = PHYS[:5]                                  # m1, m2, a, p0, e0: the set of the nD test
CL = 0.99                                        # confidence level of the nD critical SNR (was 0.90)
SNR0, RHO_TARGET = 20.0, 35.0                    # signal SNR; required nD critical SNR (99 %)
D_CL2 = float(chi2.ppf(CL, len(INTR)))           # chi2_5(CL)
LIMIT_ND = D_CL2 * (SNR0 / RHO_TARGET) ** 2     # D^2 limit, = 4.93

LOG_D_LO, LOG_D_HI = -8.0, 4.0   # scan range of log10 d; 1e-8 is "c fixed", 1e4 is "no prior"
N_SCAN = 241                     # coarse scan, 0.05 dex
MAX_FIT_DEGREE = 3

A_VALUES = (-0.9, -0.5, 0.0, 0.5, 0.9)
E0_VALUES = (0.1, 0.2, 0.3, 0.4, 0.5)


# ---------------------------------------------------------------- Fisher algebra
def inverse(F):
    """Inverse of an ill-conditioned (cond ~1e13) Fisher, via Jacobi rescaling to unit diagonal."""
    s = np.sqrt(np.diag(F))
    return np.linalg.inv(F / np.outer(s, s)) / np.outer(s, s)


class Point:
    """One grid point: its Fisher, bias and the prior that d sets."""

    def __init__(self, p):
        d = json.loads((FISHER_DIR / f"fisher_idx{p}.json").read_text())
        names = d["names"]
        self.p = p
        self.F = np.asarray(d["fisher"])
        self.i_phys = [names.index(n) for n in PHYS]
        self.i_dev = [names.index(n) for n in DEV]
        theta, bias = np.asarray(d["theta"]), np.asarray(d["bias"])
        self.b = bias[self.i_phys]                         # best fit - injection
        self.c_fit = theta[self.i_dev]
        inj = dict(zip(names, theta - bias))
        self.a, self.e0 = inj["a"], inj["e0"]
        self.a_grid = A_VALUES[p % 5]                      # idx = e0_index * 5 + a_index
        self.e0_grid = E0_VALUES[p // 5]

        cov = inverse(self.F)
        self.sigma_c = np.sqrt(np.diag(cov)[self.i_dev])  # marginal sigma of c, no prior: the unit of d
        self.sigma_free = np.sqrt(np.diag(cov)[self.i_phys])

    def covariance(self, d):
        """Posterior covariance of the 9 physical parameters with prior width d * sigma_c on each coefficient."""
        F = self.F.copy()
        F[self.i_dev, self.i_dev] += 1.0 / (d * self.sigma_c) ** 2
        return inverse(F)[np.ix_(self.i_phys, self.i_phys)]

    def tests(self, d):
        """(max 1D |b|/sigma, D^2) at prior width d."""
        S = self.covariance(d)
        sig = np.sqrt(np.diag(S))
        return float(np.max(np.abs(self.b) / sig)), d2_intrinsic(S, self.b)


def d2_intrinsic(S, b):
    """D^2 over the intrinsic five, from the 9 x 9 physical covariance (PHYS starts with m1, m2, a, p0, e0)."""
    k = len(INTR)
    return float(b[:k] @ np.linalg.solve(S[:k, :k], b[:k]))


def rho_crit(D2):
    """nD critical SNR at CL: SNR0 D_CL / D."""
    return float(SNR0 * np.sqrt(D_CL2 / D2))


# ---------------------------------------------------------------- d_min search
def passes(pt, d, which):
    m1d, D2 = pt.tests(d)
    ok1, okn = m1d <= LIMIT_1D, D2 <= LIMIT_ND
    return {"1d": ok1, "nd": okn, "both": ok1 and okn}[which]


def find_dmin(pt, scan, which):
    """Smallest d passing the test: the largest failing d on the scan, refined by bisection to the next pass.

    Returns None if even the smallest d (c fixed) passes, inf if the largest d (no prior) fails. Also returns the
    number of fail->pass switches on the scan, to flag a non-monotonic test.
    """
    ok = np.array([passes(pt, 10 ** x, which) for x in scan])
    switches = int(np.sum(ok[1:] != ok[:-1]))
    if ok.all():
        return None, switches
    if not ok[-1]:
        return float("inf"), switches
    k = int(np.max(np.nonzero(~ok)[0]))             # last failing grid value; scan[k + 1] passes
    lo, hi = scan[k], scan[k + 1]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if passes(pt, 10 ** mid, which) else (mid, hi)
    return float(10 ** hi), switches


# ---------------------------------------------------------------- smooth fit of log10 d_min(a, e0)
def design(a, e0, deg):
    """Monomials a^i e0^j with i + j <= deg (e0 centred at 0.3 and scaled so both span ~[-1, 1])."""
    x, y = np.asarray(a, float), (np.asarray(e0, float) - 0.3) / 0.2
    cols, labels = [np.ones_like(x)], ["1"]
    for n in range(1, deg + 1):
        for combo in combinations_with_replacement("xy", n):
            i, j = combo.count("x"), combo.count("y")
            cols.append(x ** i * y ** j)
            labels.append("a" * i + "e" * j)
    return np.column_stack(cols), labels


def fit_surface(a, e0, logd):
    """Pick the polynomial degree by leave-one-out RMS, then fit all points with it."""
    a, e0, logd = map(np.asarray, (a, e0, logd))
    best = None
    for deg in range(1, MAX_FIT_DEGREE + 1):
        X, labels = design(a, e0, deg)
        if X.shape[1] >= len(logd) - 2:
            break
        loo = []
        for k in range(len(logd)):
            keep = np.arange(len(logd)) != k
            coef = np.linalg.lstsq(X[keep], logd[keep], rcond=None)[0]
            loo.append(X[k] @ coef - logd[k])
        loo_rms = float(np.sqrt(np.mean(np.square(loo))))
        if best is None or loo_rms < best["loo_rms"]:
            coef = np.linalg.lstsq(X, logd, rcond=None)[0]
            best = dict(degree=deg, terms=labels, coef=coef.tolist(), loo_rms=loo_rms,
                        rms=float(np.sqrt(np.mean((X @ coef - logd) ** 2))))
    return best


def eval_surface(fit, a, e0):
    X, _ = design(np.atleast_1d(a), np.atleast_1d(e0), fit["degree"])
    return X @ np.asarray(fit["coef"])


# ---------------------------------------------------------------- per-point results
def analyse(pt, scan):
    row = dict(point=pt.p, a=pt.a_grid, e0=pt.e0_grid, c_fit=pt.c_fit.tolist(), sigma_c=pt.sigma_c.tolist(),
               sigma_free=pt.sigma_free.tolist())
    row["no_prior"] = dict(zip(("max1d", "D2"), pt.tests(10 ** LOG_D_HI)))
    row["c_fixed"] = dict(zip(("max1d", "D2"), pt.tests(10 ** LOG_D_LO)))
    for which in ("1d", "nd", "both"):
        dmin, sw = find_dmin(pt, scan, which)
        entry = dict(d_min=dmin, switches=sw)
        if dmin is not None and np.isfinite(dmin):
            S = pt.covariance(dmin)
            sig = np.sqrt(np.diag(S))
            entry.update(sigma_prior=(dmin * pt.sigma_c).tolist(),
                         shrink=(sig / pt.sigma_free).tolist(),
                         max1d=float(np.max(np.abs(pt.b) / sig)),
                         D2=d2_intrinsic(S, pt.b), rho_crit=rho_crit(d2_intrinsic(S, pt.b)))
        row[which] = entry
    return row


def fmt_d(x):
    if x is None:
        return "c fixed ok"
    if not np.isfinite(x):
        return "fails w/o prior"
    return f"{x:.3g}"


# ---------------------------------------------------------------- output
def write_markdown(rows, fits):
    L = ["# Prior on the REL4_1 coefficients: tightest width that keeps the injection in the posterior", "",
         "Prior N(c_fit, (d σ_c)²) on each of c_p, c_e, c_Omphi, c_Omr (σ_c = marginal Fisher σ without prior, one "
         "shared d). Fisher: `EMRI_rel_4/results/fisher_at_best_refit`. Tests: "
         f"1D max |b|/σ ≤ {LIMIT_1D:g} (9 physical); nD: ρ_crit({CL:.0%}) ≥ {RHO_TARGET:g}, i.e. D² = bᵀΣ⁻¹b over m1, m2, a, p0, e0 "
         f"≤ χ²₅({CL:.0%}) (20/{RHO_TARGET:g})² = {LIMIT_ND:.2f}. "
         "d_min = smallest d that passes. \"c fixed ok\" = passes even with c fixed (d → 0).", "",
         "## d_min per point", "",
         "| point | a | e0 | max 1D b/σ: no prior, c fixed | D²: no prior, c fixed | d_min 1D | d_min nD | d_min both "
         "| σ_prior at d_min both (c_p, c_e, c_Omphi, c_Omr) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sp = r["both"].get("sigma_prior")
        L.append(f"| idx{r['point']} | {r['a']:+.1f} | {r['e0']:.1f} "
                 f"| {r['no_prior']['max1d']:.3g}, {r['c_fixed']['max1d']:.3g} "
                 f"| {r['no_prior']['D2']:.3g}, {r['c_fixed']['D2']:.3g} "
                 f"| {fmt_d(r['1d']['d_min'])} | {fmt_d(r['nd']['d_min'])} | {fmt_d(r['both']['d_min'])} "
                 f"| {', '.join(f'{x:.3g}' for x in sp) if sp else '—'} |")

    L += ["", "## σ shrink at d_min (both): σ(d_min) / σ(no prior)", "",
          "| point | " + " | ".join(PHYS) + " | c_fit (c_p, c_e, c_Omphi, c_Omr) |",
          "|---" * (len(PHYS) + 2) + "|"]
    for r in rows:
        sh = r["both"].get("shrink")
        cells = " | ".join(f"{x:.3g}" for x in sh) if sh else " | ".join("—" for _ in PHYS)
        L.append(f"| idx{r['point']} | {cells} | {', '.join(f'{x:.3g}' for x in r['c_fit'])} |")

    L += ["", "## Smooth fit of log10 d_min(a, e0)", "",
          f"Polynomial in a and y = (e0 − 0.3)/0.2, total degree chosen by leave-one-out RMS (≤ {MAX_FIT_DEGREE}); "
          f"idx{', idx'.join(str(p) for p in sorted(EXCLUDE_FROM_FIT))} left out, and points without a finite d_min.",
          "", "| test | points used | valid for a in | degree | RMS (dex) | leave-one-out RMS (dex) | coefficients |",
          "|---|---|---|---|---|---|---|"]
    for which, f in fits.items():
        if f is None:
            L.append(f"| {which} | too few finite points | | | | | |")
            continue
        terms = ", ".join(f"{t}: {c:+.4g}" for t, c in zip(f["terms"], f["coef"]))
        L.append(f"| {which} | {f['n']} | [{f['a_range'][0]:+.1f}, {f['a_range'][1]:+.1f}] | {f['degree']} "
                 f"| {f['rms']:.3f} | {f['loo_rms']:.3f} | {terms} |")
    L += ["", "Monomial labels: `a` = a, `e` = y; e.g. `ae` = a·y. d_min = 10^(sum of coef × monomial).", ""]
    flagged = [f"idx{r['point']} ({w})" for r in rows for w in ("1d", "nd", "both") if r[w]["switches"] > 1]
    L.append("Non-monotonic tests (more than one fail/pass switch on the scan): "
             + (", ".join(flagged) if flagged else "none") + ".")
    (OUT_RES / "prior_dmin.md").write_text("\n".join(L) + "\n")


def plot_curves(points, scan):
    """max 1D b/sigma and D^2 against d, one panel per spin, one line per e0."""
    fig, ax = plt.subplots(2, 5, figsize=(20, 7.5), sharex=True, sharey="row")
    colors = plt.cm.viridis(np.linspace(0, 0.9, 5))
    xs = scan[::4]
    for pt in points:
        col = A_VALUES.index(pt.a_grid)
        m1d, D2 = np.array([pt.tests(10 ** x) for x in xs]).T
        c = colors[E0_VALUES.index(pt.e0_grid)]
        ls = ":" if pt.p in EXCLUDE_FROM_FIT else "-"
        ax[0, col].loglog(10 ** xs, m1d, ls, color=c, lw=1.5, label=f"e0={pt.e0_grid:.1f} (idx{pt.p})")
        ax[1, col].loglog(10 ** xs, D2, ls, color=c, lw=1.5)
    for col, a in enumerate(A_VALUES):
        ax[0, col].axhline(LIMIT_1D, color="k", lw=0.8, ls="--")
        ax[1, col].axhline(LIMIT_ND, color="k", lw=0.8, ls="--")
        ax[0, col].set_title(f"a = {a:+.1f}")
        ax[1, col].set_xlabel("d  (σ_prior = d · σ_c, marginal)")
        ax[0, col].legend(fontsize=7)
    ax[0, 0].set_ylabel("max 1D |b|/σ (9 physical)")
    ax[1, 0].set_ylabel("D² = bᵀΣ⁻¹b (m1, m2, a, p0, e0)")
    fig.suptitle(f"REL4_1, prior N(c_fit, (d σ_c)²) on the 4 coefficients; dashed: 2σ and D² for ρ_crit = {RHO_TARGET:g}")
    fig.tight_layout()
    fig.savefig(OUT_PLOT / "prior_curves.png", dpi=130)
    plt.close(fig)


def plot_dmin(rows, fits):
    """d_min against a, one line per e0, with the smooth fit."""
    fig, ax = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
    colors = plt.cm.viridis(np.linspace(0, 0.9, 5))
    for k, which in enumerate(("1d", "nd", "both")):
        if fits.get(which):   # draw the fit only over the spins it was made from, no extrapolation
            a_fine = np.linspace(*fits[which]["a_range"], 100)
        for j, e0 in enumerate(E0_VALUES):
            sel = [r for r in rows if r["e0"] == e0 and r[which]["d_min"] is not None
                   and np.isfinite(r[which]["d_min"])]
            ax[k].semilogy([r["a"] for r in sel], [r[which]["d_min"] for r in sel], "o", color=colors[j],
                           label=f"e0={e0:.1f}")
            for r in sel:
                if r["point"] in EXCLUDE_FROM_FIT:
                    ax[k].semilogy(r["a"], r[which]["d_min"], "x", color="r", ms=10)
            if fits.get(which):
                ax[k].semilogy(a_fine, 10 ** eval_surface(fits[which], a_fine, np.full_like(a_fine, e0)), "-",
                               color=colors[j], lw=1)
        fixed = [r for r in rows if r[which]["d_min"] is None]
        ax[k].set_title(f"d_min, test {which}" + (f"  ({len(fixed)} points: c fixed ok)" if fixed else ""))
        ax[k].set_xlabel("a")
    ax[0].set_ylabel("d_min")
    ax[0].legend(fontsize=8)
    fig.suptitle("Tightest prior width d_min (dots) and the smooth fit (lines); red x: excluded from the fit")
    fig.tight_layout()
    fig.savefig(OUT_PLOT / "prior_dmin.png", dpi=130)
    plt.close(fig)


def plot_dmin_grid(rows):
    """d_min on the (a, e0) grid as annotated heat maps: 1D, nD, both. Grey cell = c can be fixed (no finite d_min)."""
    from matplotlib.colors import LogNorm
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.6), layout="constrained")
    finite = [r[w]["d_min"] for r in rows for w in ("1d", "nd", "both")
              if r[w]["d_min"] is not None and np.isfinite(r[w]["d_min"])]
    norm = LogNorm(min(finite), max(finite))
    cmap = plt.cm.Blues.copy()
    cmap.set_bad("#d9d9d9")
    for k, which in enumerate(("1d", "nd", "both")):
        g = np.full((5, 5), np.nan)
        for r in rows:
            v = r[which]["d_min"]
            if v is not None and np.isfinite(v):
                g[E0_VALUES.index(r["e0"]), A_VALUES.index(r["a"])] = v
        im = ax[k].imshow(g, origin="lower", cmap=cmap, norm=norm, aspect="auto")
        for r in rows:
            y, x = E0_VALUES.index(r["e0"]), A_VALUES.index(r["a"])
            v = r[which]["d_min"]
            text = ("c fixed\nok" if v is None else
                    "no prior\n(fails already)" if not np.isfinite(v) else f"{v:.2g}")
            dark = v is not None and np.isfinite(v) and norm(v) > 0.55
            ax[k].text(x, y, text + f"\nidx{r['point']}", ha="center", va="center", fontsize=8,
                       color="white" if dark else "black")
        ax[k].set_xticks(range(5), [f"{a:+.1f}" for a in A_VALUES])
        ax[k].set_yticks(range(5), [f"{e:.1f}" for e in E0_VALUES])
        ax[k].set_xlabel("a")
        ax[k].set_ylabel("e0")
        name = {"1d": "1D: max |b|/σ ≤ 2", "nd": f"nD: ρ_crit({CL:.0%}) ≥ {RHO_TARGET:g}", "both": "both (tighter)"}
        ax[k].set_title(f"d_min, {name[which]}")
    fig.colorbar(im, ax=ax, label="d_min  (σ_prior = d · marginal σ_c)", shrink=0.9)
    fig.suptitle(f"prior_2: tightest prior width d_min per grid point (nD: ρ_crit ≥ {RHO_TARGET:g}; idx4 is a failed climb)")
    fig.savefig(OUT_PLOT / "prior_dmin_grid.png", dpi=140)
    plt.close(fig)


def plot_shrink(rows):
    """sigma(d_min both)/sigma(no prior) for the 5 intrinsic parameters, against a."""
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.5), sharey=True)
    colors = plt.cm.viridis(np.linspace(0, 0.9, 5))
    for i, name in enumerate(PHYS[:5]):
        for j, e0 in enumerate(E0_VALUES):
            sel = [r for r in rows if r["e0"] == e0 and r["both"].get("shrink")]
            ax[i].semilogy([r["a"] for r in sel], [r["both"]["shrink"][i] for r in sel], "o-", color=colors[j],
                           label=f"e0={e0:.1f}")
        ax[i].set_title(name)
        ax[i].set_xlabel("a")
    ax[0].set_ylabel("σ(d_min) / σ(no prior)")
    ax[0].legend(fontsize=8)
    fig.suptitle("Shrink of the marginal σ at d_min (both tests)")
    fig.tight_layout()
    fig.savefig(OUT_PLOT / "prior_shrink.png", dpi=130)
    plt.close(fig)


def main():
    OUT_RES.mkdir(exist_ok=True)
    OUT_PLOT.mkdir(exist_ok=True)
    scan = np.linspace(LOG_D_LO, LOG_D_HI, N_SCAN)
    points = [Point(p) for p in POINTS]
    rows = [analyse(pt, scan) for pt in points]
    for r in rows:
        print(f"idx{r['point']:<3d} a={r['a']:+.1f} e0={r['e0']:.1f}  d_min 1D {fmt_d(r['1d']['d_min']):>16s}"
              f"  nD {fmt_d(r['nd']['d_min']):>16s}  both {fmt_d(r['both']['d_min']):>16s}", flush=True)

    fits = {}
    for which in ("1d", "nd", "both"):
        use = [r for r in rows if r["point"] not in EXCLUDE_FROM_FIT and r[which]["d_min"] is not None
               and np.isfinite(r[which]["d_min"])]
        fit = fit_surface([r["a"] for r in use], [r["e0"] for r in use],
                          [np.log10(r[which]["d_min"]) for r in use]) if len(use) >= 6 else None
        if fit:
            fit["n"] = len(use)
            fit["a_range"] = [min(r["a"] for r in use), max(r["a"] for r in use)]   # valid only inside
        fits[which] = fit

    out = dict(fisher=str(FISHER_DIR), phys=PHYS, dev=DEV, limit_1d=LIMIT_1D, limit_nd=LIMIT_ND, rho_target=RHO_TARGET,
               d_definition="sigma_prior = d * marginal Fisher sigma of c (no prior); prior centred on c_fit",
               excluded_from_fit=sorted(EXCLUDE_FROM_FIT), points=rows, fits=fits)
    (OUT_RES / "prior_dmin.json").write_text(json.dumps(out, indent=1, default=float))
    write_markdown(rows, fits)
    plot_curves(points, scan)
    plot_dmin(rows, fits)
    plot_dmin_grid(rows)
    plot_shrink(rows)
    print("-> results/prior_dmin.md, results/prior_dmin.json, plots/prior_{curves,dmin,dmin_grid,shrink}.png")


if __name__ == "__main__":
    main()
