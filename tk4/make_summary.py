"""Fits, bias ratio r, conditioning and intrinsic critical SNR of the 0PA + TK4 template -> results/summary.md

    r_i = |b_0PA,i| / |b_TK4,i|,  i in (m1, m2, a, p0, e0)      (r > 1: TK4 lands closer to the injection than 0PA)
    per point: the median over the five; overall: the median over the points, by spin and by parameter.
    D^2 = b^T Sigma_S^-1 b, Sigma_S the intrinsic block of Gamma^-1 (everything else marginalised);
    rho_crit = 20 D_CL / D,  D_CL^2 = chi^2_5 quantile at CL.
0PA from config.BASELINE_FISHERS (its own best fit and Fisher), TK4 from fisher_at_best.py.
Run (from the grid folder):  python make_summary.py
"""
import json

import numpy as np
from scipy import stats

import config as C
from .deviation import EQUATION
from .fisher_at_best import FISHER_DIR

INTRINSIC = ["m1", "m2", "a", "p0", "e0"]
SNR0 = 20.0
CLS = (0.90, 0.99)
PAIRS = (("c_p", "m1"), ("c_p", "m2"), ("c_p", "p0"), ("K", "m1"), ("K", "c_p"), ("c_e", "e0"), ("c_Om", "K"))


def load(path):
    return json.loads(path.read_text())


def baseline(point):
    return load(C.BASELINE_FISHERS / f"fisher_idx{point}.json")


def tk4(point):
    return load(FISHER_DIR / f"fisher_{C.point_label(point)}.json")


# --- Fisher algebra ---------------------------------------------------------------
def jacobi(G):
    s = np.sqrt(np.abs(np.diag(G)))
    return np.asarray(G) / np.outer(s, s), s


def covariance(G):
    """Gamma^-1, inverted in Jacobi-rescaled coordinates."""
    Gs, s = jacobi(np.asarray(G))
    return np.linalg.inv(Gs) / np.outer(s, s)


def intrinsic_bias(d):
    return np.array([d["bias"][d["names"].index(n)] for n in INTRINSIC])


def nd_distance(G, names, bias):
    k = [names.index(n) for n in INTRINSIC]
    Sigma, b = covariance(G)[np.ix_(k, k)], np.array([bias[i] for i in k])
    return float(np.sqrt(b @ np.linalg.solve(Sigma, b)))


def rho_crit(D, cl):
    return SNR0 * float(np.sqrt(stats.chi2.ppf(cl, len(INTRINSIC)))) / D


def conditioning(d):
    """Condition number of the Jacobi-rescaled Fisher and the correlations in PAIRS."""
    G, names = np.asarray(d["fisher"]), d["names"]
    Sig = covariance(G)
    sd = np.sqrt(np.abs(np.diag(Sig)))
    corr = [float(Sig[names.index(a), names.index(b)] / (sd[names.index(a)] * sd[names.index(b)])) for a, b in PAIRS]
    return float(np.linalg.cond(jacobi(G)[0])), corr


# --- tables -----------------------------------------------------------------------
def r_section(points):
    """Per-point r table and its medians."""
    R = np.array([np.abs(intrinsic_bias(baseline(p))) / np.abs(intrinsic_bias(tk4(p))) for p in points])
    a = np.array([round(tk4(p)["a_inj"], 1) for p in points])
    med = np.median(R, axis=1)
    out = ["## Bias ratio r = |b_0PA| / |b_TK4| (r > 1: TK4 closer to the injection)", "",
           "| point | a | r m1 | r m2 | r a | r p0 | r e0 | median r |", "|---|---|---|---|---|---|---|---|"]
    out += [f"| idx{p} | {ai:+.1f} | " + " | ".join(f"{x:.3g}" for x in row) + f" | **{m:.3g}** |"
            for p, ai, row, m in zip(points, a, R, med)]
    out += ["", f"Median r over the points: **{np.median(med):.3g}**; median r >= 1 at {(med >= 1).sum()}/{len(med)} "
            "points.", "",
            "By spin: " + ", ".join(f"a = {s:+.1f}: {np.median(med[a == s]):.3g}" for s in sorted(set(a))), "",
            "By parameter (median over the points): "
            + ", ".join(f"{n} {np.median(R[:, i]):.3g} (r >= 1 at {(R[:, i] >= 1).sum()})"
                        for i, n in enumerate(INTRINSIC)), ""]
    return out


def main():
    points = [p for p in C.POINTS if (FISHER_DIR / f"fisher_{C.point_label(p)}.json").exists()]
    out = [f"# {C.GRID}: 1PA signal, 0PA + TK4 template", "", f"{EQUATION},  X = pdot, edot, Omega_phi, Omega_r", "",
           "## Fits", "",
           "| point | arm | overlap | 1 - O | gain vs 0PA | " + " | ".join(C.DEV_SLOTS) + " |",
           "|---|---|---|---|---|" + "---|" * len(C.DEV_SLOTS)]
    for p in points:
        d, th = tk4(p), dict(zip(tk4(p)["names"], tk4(p)["theta"]))
        mis = 1 - d["final_eval"]["overlap"]
        gain = (1 - baseline(p)["final_eval"]["overlap"]) / mis
        out.append(f"| idx{p}{' (running)' if d['running'] else ''} | {d['arm']} | {d['final_eval']['overlap']:.10f} | "
                   f"{mis:.3e} | {gain:.3g}x | " + " | ".join(f"{th[n]:+.6g}" for n in C.DEV_SLOTS) + " |")
    out += [""] + r_section(points)
    out += [f"## Conditioning of the {len(C.FIT_PARAMS)}-parameter Fisher (Jacobi-rescaled)", "",
            "| point | cond | " + " | ".join(f"corr {a}-{b}" for a, b in PAIRS) + " |", "|---|---|" + "---|" * len(PAIRS)]
    for p in points:
        cond, corr = conditioning(tk4(p))
        out.append(f"| idx{p} | {cond:.2e} | " + " | ".join(f"{v:+.4f}" for v in corr) + " |")
    out += ["", "## Critical SNR, intrinsic parameters, each template at its own Fisher", "",
            "| point | rho_crit 90% 0PA | rho_crit 90% TK4 | rho_crit 99% TK4 | TK4 90%, steps doubled |",
            "|---|---|---|---|---|"]
    for p in points:
        b, d = baseline(p), tk4(p)
        D0, D = nd_distance(b["fisher"], b["names"], b["bias"]), nd_distance(d["fisher"], d["names"], d["bias"])
        D2 = nd_distance(d["fisher_doubled_steps"], d["names"], d["bias"])
        out.append(f"| idx{p} | {rho_crit(D0, CLS[0]):.3g} | {rho_crit(D, CLS[0]):.3g} | {rho_crit(D, CLS[1]):.3g} | "
                   f"{rho_crit(D2, CLS[0]):.3g} |")
    out += ["", "## Best-fit vectors", "", "```"]
    out += [f"idx{p}: " + ", ".join(f"{n}={v!r}" for n, v in zip(tk4(p)["names"], tk4(p)["theta"])) for p in points]
    text = "\n".join(out + ["```"]) + "\n"
    (C.OUT_ROOT / "summary.md").write_text(text)
    print(text)
