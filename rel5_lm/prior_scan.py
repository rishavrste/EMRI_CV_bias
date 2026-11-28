"""Degenerate coefficient directions at the start of a prior arm, and a linear scan of prior settings (CPU).

From results/start_fisher/fisher_{label}.json (start_fisher.py): data Fisher G and gradient g at the start theta0.

1. Degenerate directions. Sigma = G^-1, Sigma_cc its coefficient block, R its correlation matrix:
       modes     eigenvalues lam_j of R (sum = number of coefficients) and what each flat mode u_j is made of
       trades    for each intrinsic X: sigma_X / sigma_X(coefficients fixed)  (how much the coefficients loosen X)
                 and the coefficient most correlated with X
2. Linear scan. One Gauss-Newton step from theta0 with the prior of prior.py centred on theta0's coefficients:
       delta = (G + F)^-1 g,   predicted bias = theta0 + delta - injection,   r_X = |b_0PA,X| / |b_X|,
       predicted chi2 = chi2_0 - 2 delta.g + delta.G.delta          (1 - O ~ chi2 / (2 rho^2))
   for every direction set of DIR_SETS and width of WIDTHS. "no prior" (F = 0) shows where the free LM heads;
   "start" (delta = 0) is the CPU fit itself. A linear prediction: the real climb can end elsewhere.
    -> results/prior_scan.md

Run (CPU, from the grid folder):  python prior_scan.py
"""
import json

import numpy as np

import config as C
from . import prior as PR

INTRINSIC = ["m1", "m2", "a", "p0", "e0"]
WIDTHS = (1.0, 0.3, 0.1, 0.03, 0.01)
DIR_SETS = (("all",), ("u1",), ("u1", "u2"), ("u1", "u2", "u3"), ("w_m2",), ("w_a",), ("w_m2", "w_a"),
            ("u1", "w_m2", "w_a"), ("u1", "u2", "w_m2", "w_a"), ("w_m1", "w_m2", "w_a", "w_p0", "w_e0"))
SNR = 20.0
FILES = C.OUT_ROOT / "start_fisher"


# --- inputs --------------------------------------------------------------------------------
def load(point):
    d = json.loads((FILES / f"fisher_{C.point_label(point)}.json").read_text())
    return {k: (np.array(d[k]) if k in ("fisher", "gradient", "theta_start", "theta_inj") else d[k]) for k in d}


def points():
    return [p for p in C.POINTS if (FILES / f"fisher_{C.point_label(p)}.json").exists()]


def bias_0pa(point, d):
    """0PA best fit - injection for the intrinsic parameters."""
    fit = json.loads(C.OLD_BEST_FITS.read_text())[C.ACCEPT_FLOOR][point]["theta_final"]
    return np.array([fit[n] - d["theta_inj"][d["names"].index(n)] for n in INTRINSIC])


# --- degenerate directions -------------------------------------------------------------------
def modes(d):
    """Correlation eigenvalues (descending) and eigenvectors of the coefficient block."""
    ic = PR.coeff_index(d["names"])
    S = PR.covariance(d["fisher"])
    _, evals, evecs = PR.correlation_modes(S[np.ix_(ic, ic)])
    return evals[::-1], evecs[:, ::-1]


def trades(d):
    """Per intrinsic X: sigma_X / sigma_X(coefficients fixed), and (coefficient, correlation) of the strongest trade."""
    names, G = d["names"], d["fisher"]
    S = PR.covariance(G)
    sig = np.sqrt(np.diag(S))
    n_phys = len(C.PHYS)
    sig_fixed = np.sqrt(np.diag(PR.covariance(G[:n_phys, :n_phys])))
    out = {}
    for X in INTRINSIC:
        i = names.index(X)
        corr = S[i, n_phys:] / (sig[i] * sig[n_phys:])
        k = int(np.argmax(np.abs(corr)))
        out[X] = (sig[i] / sig_fixed[i], C.DEV_SLOTS[k], corr[k])
    return out


def mode_text(vec):
    """The three largest components of a mode, e.g. '+0.71 C_p -0.62 D_p +0.30 C_e'."""
    order = np.argsort(-np.abs(vec))[:3]
    return " ".join(f"{vec[k]:+.2f} {C.DEV_SLOTS[k]}" for k in order)


# --- linear prediction -------------------------------------------------------------------------
def step(d, F):
    """One Gauss-Newton step with prior Fisher F (centre = the start): delta and the predicted chi2."""
    G, g = d["fisher"], d["gradient"]
    A = G + F
    s = np.sqrt(np.abs(np.diag(A)))
    delta = np.linalg.solve(A / np.outer(s, s), g / s) / s
    return delta, d["start_eval"]["chi2"] - 2 * delta @ g + delta @ G @ delta


def ratios(d, delta, b0):
    names = d["names"]
    b = np.array([d["theta_start"][names.index(n)] + delta[names.index(n)] - d["theta_inj"][names.index(n)]
                  for n in INTRINSIC])
    return np.abs(b0) / np.maximum(np.abs(b), 1e-300)


def prior_F(d, dirs, k):
    return PR.prior_from_fisher(d["fisher"], d["names"], d["theta_start"], k, dirs)["F"]


def predict(d, b0, dirs=None, k=None, stay=False):
    """(r of the five intrinsics, predicted 1 - O) for one setting; dirs None = no prior; stay = the start itself."""
    n = len(d["names"])
    if stay:
        delta, chi2 = np.zeros(n), d["start_eval"]["chi2"]
    else:
        delta, chi2 = step(d, np.zeros((n, n)) if dirs is None else prior_F(d, dirs, k))
    return ratios(d, delta, b0), chi2 / (2 * SNR ** 2)


# --- report ----------------------------------------------------------------------------------------
def directions_section(D):
    out = ["## 1. Degenerate coefficient directions at the start", "",
           "Correlation eigenvalues of the coefficient block (sum = %d; a mode with lam > 1 is flatter than an "
           "independent coefficient), the two flattest modes, and the coefficients' effect on each intrinsic "
           "parameter: sigma / sigma(coefficients fixed) [most correlated coefficient, correlation]." % len(C.DEV_SLOTS), "",
           "| point | a | eigenvalues | u1 | u2 | " + " | ".join(INTRINSIC) + " |", "|---|---|---|---|---|" + "---|" * len(INTRINSIC)]
    for p, d in D.items():
        ev, vec = modes(d)
        tr = trades(d)
        out.append(f"| idx{p} | {d['theta_inj'][d['names'].index('a')]:+.1f} | " + " ".join(f"{x:.2g}" for x in ev)
                   + f" | {mode_text(vec[:, 0])} | {mode_text(vec[:, 1])} | "
                   + " | ".join(f"{tr[X][0]:.3g} [{tr[X][1]} {tr[X][2]:+.2f}]" for X in INTRINSIC) + " |")
    return out


def scan(D, B):
    """{setting: (per-point worst r, per-point 1 - O)} for the reference rows and every (dirs, k)."""
    rows = {"start (CPU fit, no step)": dict(stay=True), "no prior (free step)": {}}
    rows.update({f"{'+'.join(dirs)}, k = {k:g}": dict(dirs=dirs, k=k) for dirs in DIR_SETS for k in WIDTHS})
    out = {}
    for name, kw in rows.items():
        res = [predict(D[p], B[p], **kw) for p in D]
        out[name] = (np.array([r for r, _ in res]), np.array([m for _, m in res]))
    return out


def scan_section(D, res):
    hi = [i for i, d in enumerate(D.values()) if d["theta_inj"][d["names"].index("a")] > 0.8]
    out = ["", "## 2. Linear scan of prior settings (centre = the start coefficients)", "",
           f"{len(D)} points; r = |b_0PA| / |b| over {', '.join(INTRINSIC)}; 1 - O at SNR {SNR:g}.", "",
           "| setting | all five r >= 1 | at a = +0.9 | median worst r | r >= 1 count " + " / ".join(INTRINSIC)
           + " | max 1 - O |", "|---|---|---|---|---|---|"]
    for name, (R, M) in res.items():
        worst = R.min(axis=1)
        out.append(f"| {name} | {int((worst >= 1).sum())}/{len(worst)} | {int((worst[hi] >= 1).sum())}/{len(hi)} | "
                   f"{np.median(worst):.2f} | " + " / ".join(str(int(x)) for x in (R >= 1).sum(axis=0))
                   + f" | {M.max():.1e} |")
    return out


def best_section(D, res):
    """Per-point r of the best prior setting (most points with all five r >= 1, then the highest median worst r)."""
    priors = {n: v for n, v in res.items() if "k =" in n}
    best = max(priors, key=lambda n: ((priors[n][0].min(axis=1) >= 1).sum(), np.median(priors[n][0].min(axis=1))))
    R, M = res[best]
    out = ["", f"## 3. Per point, best setting: {best}", "", "| point | a | " + " | ".join(INTRINSIC) + " | 1 - O | 0PA 1 - O |",
           "|---|---|" + "---|" * (len(INTRINSIC) + 2)]
    floor = json.loads(C.OLD_BEST_FITS.read_text())[C.ACCEPT_FLOOR]
    for (p, d), r, m in zip(D.items(), R, M):
        out.append(f"| idx{p} | {d['theta_inj'][d['names'].index('a')]:+.1f} | " + " | ".join(
            (f"**{x:.2f}**" if x < 1 else f"{x:.2f}") for x in r) + f" | {m:.1e} | {1 - floor[p]['final_eval']['overlap']:.1e} |")
    return out


def main():
    D = {p: load(p) for p in points()}
    B = {p: bias_0pa(p, d) for p, d in D.items()}
    res = scan(D, B)
    text = "\n".join([f"# Prior scan, {C.GRID} {C.TEMPLATE}: {len(D)} points, start = {next(iter(D.values()))['start']}", ""]
                     + directions_section(D) + scan_section(D, res) + best_section(D, res)) + "\n"
    (C.OUT_ROOT / "prior_scan.md").write_text(text)
    print(text)
