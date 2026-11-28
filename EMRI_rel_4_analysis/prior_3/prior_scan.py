"""prior_3: as ../prior_2 (same tests, same d_min scan and fit), but the prior constrains only TWO directions of the
four deviation coefficients: the two whose constraint shrinks the intrinsic parameters most.

Idea
----
The 13-parameter REL4_1 Fisher (9 physical + c_p, c_e, c_Omphi, c_Omr) has c almost degenerate with m1, m2, p0, so
the deviation inflates the physical sigma. Here two combinations u_k = v_k . c get a prior. From the no-prior
covariance Sigma = Gamma^-1 (S = m1, m2, a, p0, e0), fixing u = v . c lowers each sigma_i^2 (i in S) by the fraction
corr(u, theta_i)^2, so we maximise the summed fractional drop

    g(v) = sum_i corr(u, theta_i)^2 = v^T Sigma_cS W Sigma_Sc v / v^T Sigma_cc v,     W = diag(1 / sigma_i^2)

(0 <= g <= 5). v_1, v_2 = the top two generalised eigenvectors (Sigma_cS W Sigma_Sc v = g Sigma_cc v); they are
uncorrelated (v_1^T Sigma_cc v_2 = 0), so two independent 1D priors are well defined. Each is normalised to |v_k| = 1,
sigma_u,k = sqrt(v_k^T Sigma_cc v_k) is the marginal sigma of u_k.
(Earlier versions, replaced: one direction, the largest-variance eigenvector of Sigma_cc (shrank m1, m2, a, p0 by only
0.6-0.95 at several a < 0 points); then one direction maximising the 5D canonical correlation, which was numerically
meaningless: every c direction has canonical correlation ~1 with S, rho^2 came out > 1.)

Each u_k gets a 1D Gaussian centred on the best fit (so the MAP does not move), with one shared d:

    sigma_prior,k = d * sigma_u,k,      prior Fisher on the c block = sum_k v_k v_k^T / sigma_prior,k^2

The other two directions of c stay free. Sigma(d) = (Gamma + prior Fisher)^-1, computed as an exact rank-2 (Woodbury)
update of Sigma; 9 physical parameters. The bias b = best fit - injection is fixed. Two tests (as prior_2):

    1D:  max_i |b_i| / sigma_i(d)       <= 2               (2 sigma, 9 physical parameters)
    nD:  rho_crit(d) = 20 D_CL / D(d) >= 25, D^2 = b_S^T Sigma_SS(d)^-1 b_S over the intrinsic S = m1, m2, a, p0, e0,
         D_CL^2 = chi2_5(0.99)  (the 99 % nD rho_crit of the EMRI_rel_4 plots), i.e.  D^2 <= chi2_5(0.99) (20/25)^2 = 9.66

d_min is the smallest d that still passes a test (found on a log grid, refined by bisection). Reported per point:
d_min for 1D, nD and both, and the sigma shrink sigma(d_min)/sigma(no prior). If a test still passes with u fixed
(d -> 0) its d_min is None ("u can be fixed"); if it fails without a prior, d_min is inf.

log10 d_min is then fitted with a low-order polynomial in (a, e0) (idx4, a failed climb, left out; the degree is
picked by leave-one-out error), so d_min can be read at any (a, e0).

The d USED for the prior ("used", read by make_prior_plots.py): d_min of test "both" where it is finite; at every other
point (u can be fixed, or the test fails even without a prior) the smooth fit of "both", evaluated there and
extrapolated outside the a range of its points. At fit points the test is met exactly; at filled points it may not be
(reported).

Input:  EMRI_rel_4/results/fisher_at_best_refit/fisher_idx{p}.json   (the recommended Fisher set)
Output: prior_3/results/prior_dmin.json, prior_3/results/prior_dmin.md, prior_3/plots/*.png

Run (login node, from EMRI_rel_4_analysis/prior_3):  python prior_scan.py
"""
import sys
import json
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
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
SNR0, RHO_TARGET = 20.0, 25.0                    # signal SNR; required nD critical SNR (99 %)
D_CL2 = float(chi2.ppf(CL, len(INTR)))           # chi2_5(CL)
LIMIT_ND = D_CL2 * (SNR0 / RHO_TARGET) ** 2     # D^2 limit, = 9.66

LOG_D_LO, LOG_D_HI = -8.0, 4.0   # scan range of log10 d; 1e-8 is "u fixed", 1e4 is "no prior"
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
        self.cov = cov                                       # no-prior covariance, all 13 parameters
        self.sigma_c = np.sqrt(np.diag(cov)[self.i_dev])  # marginal sigma of each c, no prior (reported only)
        self.sigma_free = np.sqrt(np.diag(cov)[self.i_phys])

        # the two c-directions whose constraint shrinks sigma of m1, m2, a, p0, e0 most (see the module docstring)
        i_s = self.i_phys[:5]                                # m1, m2, a, p0, e0
        S_cc = cov[np.ix_(self.i_dev, self.i_dev)]
        S_cs = cov[np.ix_(self.i_dev, i_s)]
        k = np.sqrt(np.diag(S_cc))                           # work in c / sigma_c units (well conditioned)
        R_cs = S_cs / np.outer(k, self.sigma_free[:5])       # corr(c_j, theta_i)
        A = R_cs @ R_cs.T                                    # = Sigma_cS W Sigma_Sc in scaled units
        B = S_cc / np.outer(k, k)                            # correlation matrix of c
        gain, w = eigh(A, B)                                 # generalised eigenproblem, ascending
        V = []
        for col in (-1, -2):                                 # the two largest
            v = w[:, col] / k                                # back to c units
            v /= np.linalg.norm(v)
            V.append(v if v[np.argmax(np.abs(v))] > 0 else -v)   # sign: largest component positive
        self.V = np.array(V).T                               # 4 x 2, columns v_1, v_2
        self.sigma_u = np.sqrt(np.einsum("ik,ij,jk->k", self.V, S_cc, self.V))   # marginal sigma of u_1, u_2
        self.u_fit = self.V.T @ self.c_fit
        self.gain = gain[::-1].tolist()                      # g of all four directions, largest first

    def covariance(self, d):
        """Posterior covariance of the 9 physical parameters with prior width d * sigma_u,k on u_k = v_k . c (k = 1, 2).

        The prior is rank two (Fisher sum_k v_k v_k^T / (d sigma_u,k)^2 on the c block), so the posterior covariance is
        the exact Woodbury update of the no-prior covariance Sigma (stable also for d -> 0, where inverting the Fisher
        is singular):  Sigma - (Sigma W) (D + W^T Sigma W)^-1 (Sigma W)^T,  W = V on the c block, D = diag((d sigma_u,k)^2).
        """
        SW = self.cov[np.ix_(self.i_phys, self.i_dev)] @ self.V
        M = np.diag((d * self.sigma_u) ** 2) + self.V.T @ self.cov[np.ix_(self.i_dev, self.i_dev)] @ self.V
        S = self.cov[np.ix_(self.i_phys, self.i_phys)]
        return S - SW @ np.linalg.solve(M, SW.T)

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

    Returns None if even the smallest d (u fixed) passes, inf if the largest d (no prior) fails. Also returns the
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
               directions=pt.V.T.tolist(), sigma_u=pt.sigma_u.tolist(), u_fit=pt.u_fit.tolist(), gain=pt.gain,
               sigma_free=pt.sigma_free.tolist())
    row["no_prior"] = dict(zip(("max1d", "D2"), pt.tests(10 ** LOG_D_HI)))
    row["u_fixed"] = dict(zip(("max1d", "D2"), pt.tests(10 ** LOG_D_LO)))
    for which in ("1d", "nd", "both"):
        dmin, sw = find_dmin(pt, scan, which)
        entry = dict(d_min=dmin, switches=sw)
        if dmin is not None and np.isfinite(dmin):
            S = pt.covariance(dmin)
            sig = np.sqrt(np.diag(S))
            entry.update(sigma_prior=(dmin * pt.sigma_u).tolist(),
                         shrink=(sig / pt.sigma_free).tolist(),
                         max1d=float(np.max(np.abs(pt.b) / sig)),
                         D2=d2_intrinsic(S, pt.b), rho_crit=rho_crit(d2_intrinsic(S, pt.b)))
        row[which] = entry
    return row


def fmt_d(x):
    if x is None:
        return "u fixed ok"
    if not np.isfinite(x):
        return "fails w/o prior"
    return f"{x:.3g}"


# ---------------------------------------------------------------- output
def write_markdown(rows, fits):
    L = ["# Prior on the REL4_1 coefficients: tightest width that keeps the injection in the posterior", "",
         "Prior N(u_k,fit, (d σ_u,k)²) on u_k = v_k·c, k = 1, 2 only: v_1, v_2 = the two directions of (c_p, c_e, c_Omphi, c_Omr) "
         "whose constraint lowers σ² of m1, m2, a, p0, e0 most (gain g = Σ_i corr(u, θ_i)², max 5), σ_u,k = marginal σ of u_k; "
         "the other two directions of c are free. Fisher: `EMRI_rel_4/results/fisher_at_best_refit`. Tests: "
         f"1D max |b|/σ ≤ {LIMIT_1D:g} (9 physical); nD: ρ_crit({CL:.0%}) ≥ {RHO_TARGET:g}, i.e. D² = bᵀΣ⁻¹b over m1, m2, a, p0, e0 "
         f"≤ χ²₅({CL:.0%}) (20/{RHO_TARGET:g})² = {LIMIT_ND:.2f}. "
         "d_min = smallest d that passes. \"u fixed ok\" = passes even with u fixed (d → 0).", "",
         "## d_min per point", "",
         "| point | a | e0 | v_1; v_2 (c_p, c_e, c_Omphi, c_Omr) | σ_u,1, σ_u,2 | gain g: 1st … 4th | max 1D b/σ: no prior, u fixed "
         "| D²: no prior, u fixed | d_min 1D | d_min nD | d_min both | σ_prior at d_min both |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sp = r["both"].get("sigma_prior")
        L.append(f"| idx{r['point']} | {r['a']:+.1f} | {r['e0']:.1f} "
                 f"| {'; '.join(', '.join(f'{x:+.2f}' for x in v) for v in r['directions'])} | {', '.join(f'{x:.3g}' for x in r['sigma_u'])} "
                 f"| {', '.join(f'{x:.3g}' for x in r['gain'])} "
                 f"| {r['no_prior']['max1d']:.3g}, {r['u_fixed']['max1d']:.3g} "
                 f"| {r['no_prior']['D2']:.3g}, {r['u_fixed']['D2']:.3g} "
                 f"| {fmt_d(r['1d']['d_min'])} | {fmt_d(r['nd']['d_min'])} | {fmt_d(r['both']['d_min'])} "
                 f"| {', '.join(f'{x:.3g}' for x in sp) if sp else '—'} |")

    L += ["", "## d used for the prior (d_min both where finite, else the smooth fit)", "",
          f"| point | a | e0 | d used | source | σ_prior | ρ_crit({CL:.0%}) | max 1D b/σ | passes both |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        u = r["used"]
        L.append(f"| idx{r['point']} | {r['a']:+.1f} | {r['e0']:.1f} | {u['d']:.3g} | {u['source']} | {', '.join(f'{x:.3g}' for x in u['sigma_prior'])} "
                 f"| {u['rho_crit']:.3g} | {u['max1d']:.3g} | {'yes' if u['passes'] else 'no'} |")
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
        ax[1, col].set_xlabel("d  (σ_prior = d · σ_u, two c-directions)")
        ax[0, col].legend(fontsize=7)
    ax[0, 0].set_ylabel("max 1D |b|/σ (9 physical)")
    ax[1, 0].set_ylabel("D² = bᵀΣ⁻¹b (m1, m2, a, p0, e0)")
    fig.suptitle(f"REL4_1, prior on the two c-directions that shrink m1, m2, a, p0, e0 most; dashed: 2σ and D² for ρ_crit = {RHO_TARGET:g}")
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
        ax[k].set_title(f"d_min, test {which}" + (f"  ({len(fixed)} points: u fixed ok)" if fixed else ""))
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
    fig, ax = plt.subplots(1, 4, figsize=(25, 5.6), layout="constrained")
    finite = [r[w]["d_min"] for r in rows for w in ("1d", "nd", "both")
              if r[w]["d_min"] is not None and np.isfinite(r[w]["d_min"])] + [r["used"]["d"] for r in rows]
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
            text = ("u fixed\nok" if v is None else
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
    # fourth panel: the d actually used (d_min both, or the smooth fit where there is none)
    g = np.full((5, 5), np.nan)
    for r in rows:
        g[E0_VALUES.index(r["e0"]), A_VALUES.index(r["a"])] = r["used"]["d"]
    im = ax[3].imshow(g, origin="lower", cmap=cmap, norm=norm, aspect="auto")
    for r in rows:
        y, x = E0_VALUES.index(r["e0"]), A_VALUES.index(r["a"])
        u = r["used"]
        tag = "" if u["source"] == "d_min" else " (fit)"
        ax[3].text(x, y, f"{u['d']:.2g}{tag}\nρ_crit {u['rho_crit']:.3g}\nidx{r['point']}", ha="center", va="center",
                   fontsize=8, color="white" if norm(u["d"]) > 0.55 else "black")
    ax[3].set_xticks(range(5), [f"{a:+.1f}" for a in A_VALUES])
    ax[3].set_yticks(range(5), [f"{e:.1f}" for e in E0_VALUES])
    ax[3].set_xlabel("a")
    ax[3].set_ylabel("e0")
    ax[3].set_title("d used: d_min (both), smooth fit where none")
    fig.colorbar(im, ax=ax, label="d_min  (σ_prior = d · σ_u, two c-directions)", shrink=0.9)
    fig.suptitle(f"prior_3 (prior on two c-directions): d_min per grid point (nD: ρ_crit ≥ {RHO_TARGET:g}; idx4 is a failed climb)")
    fig.savefig(OUT_PLOT / "prior_dmin_grid.png", dpi=140)
    plt.close(fig)


def fill_used(points, rows, fit):
    """The d used for the prior: finite d_min (both), else the smooth fit (extrapolated); its tests and rho_crit."""
    for pt, r in zip(points, rows):
        d = r["both"]["d_min"]
        if d is not None and np.isfinite(d):
            source = "d_min"
        else:
            d = float(10 ** eval_surface(fit, r["a"], r["e0"])[0])
            source = "fit"
        S = pt.covariance(d)
        sig = np.sqrt(np.diag(S))
        D2 = d2_intrinsic(S, pt.b)
        r["used"] = dict(d=d, source=source, sigma_prior=(d * pt.sigma_u).tolist(), shrink=(sig / pt.sigma_free).tolist(),
                         max1d=float(np.max(np.abs(pt.b) / sig)), D2=D2, rho_crit=rho_crit(D2),
                         passes=bool(np.max(np.abs(pt.b) / sig) <= LIMIT_1D and D2 <= LIMIT_ND))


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
               d_definition="prior on u_k = v_k.c, k = 1, 2: top two directions of sum_i corr(u, theta_i)^2 over m1, m2, a, p0, e0; sigma_prior,k = d * sigma_u,k; centred on the fit",
               excluded_from_fit=sorted(EXCLUDE_FROM_FIT), points=rows, fits=fits)
    fill_used(points, rows, fits["both"])
    (OUT_RES / "prior_dmin.json").write_text(json.dumps(out, indent=1, default=float))
    write_markdown(rows, fits)
    plot_curves(points, scan)
    plot_dmin(rows, fits)
    plot_dmin_grid(rows)
    plot_shrink(rows)
    print("-> results/prior_dmin.md, results/prior_dmin.json, plots/prior_{curves,dmin,dmin_grid,shrink}.png")
    for r in rows:
        u = r["used"]
        print(f"idx{r['point']:<3d} d used {u['d']:.3g} ({u['source']}), rho_crit {u['rho_crit']:.3g}, max 1D {u['max1d']:.3g}")


if __name__ == "__main__":
    main()
