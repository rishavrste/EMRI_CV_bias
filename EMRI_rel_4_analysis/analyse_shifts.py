"""How stable the REL4_1 Fishers are: sigma, 1D bias/sigma, D and rho_crit over the 9 shifted Fishers of each point.

Per shift (shifted_fishers.py): positive definite? (eigvalsh of the Jacobi-rescaled Fisher), cond, the marginal
sigma of the 9 physical parameters (Jacobi-rescaled inverse), and for the intrinsic set S = m1, m2, a, p0, e0
    D = sqrt(b_S^T (Sigma_SS)^-1 b_S),   rho_crit(90%) = 20 sqrt(chi2_5(0.90)) / D,
with b the bias of the (unshifted) best fit. Per point over the positive-definite shifts: the median, and the spread
max/min. The best-fit Fisher of EMRI_rel_4 (results/fisher_at_best, free) is the reference of the repeat check
(shift 4 is the same point, recomputed).
    -> results/stability.md, results/stability.json

Run (login node, from this folder):  python analyse_shifts.py
"""
import _setup  # noqa: F401
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2

import config as C

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
REF = C.OUT_ROOT / "fisher_at_best"
N_SHIFT = 9
PHYS = C.PHYS
INTR = PHYS[:5]
D_CL = float(np.sqrt(chi2.ppf(0.90, len(INTR))))


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def covariance(F):
    d = np.sqrt(np.diag(F))
    N = F / np.outer(d, d)
    return np.linalg.inv(N) / np.outer(d, d), np.linalg.eigvalsh(N)


def stats(d):
    """sigma (PHYS), max 1D |b|/sigma (PHYS), D and rho_crit (INTR), cond, positive definite."""
    F = np.asarray(d["fisher"]); n = d["names"]; b = dict(zip(n, d["bias"]))
    S, ev = covariance(F)
    pd = bool(ev.min() > 0)
    sig = {k: float(np.sqrt(S[n.index(k), n.index(k)])) if S[n.index(k), n.index(k)] > 0 else np.nan for k in PHYS}
    k = [n.index(x) for x in INTR]
    bi = np.array([b[x] for x in INTR])
    D2 = float(bi @ np.linalg.solve(S[np.ix_(k, k)], bi))
    D = float(np.sqrt(D2)) if D2 > 0 else np.nan
    return dict(pd=pd, cond=float(ev.max() / abs(ev.min())), sigma=sig,
                max1d=float(np.nanmax([abs(b[x]) / sig[x] for x in PHYS])),
                D=D, rho90=20 * D_CL / D if D == D else np.nan)


def point_stats(p):
    shifts = {s: stats(d) for s in range(N_SHIFT) if (d := load(RES / f"shift_{s}" / f"fisher_idx{p}.json"))}
    good = [v for v in shifts.values() if v["pd"]]
    ref = load(REF / f"fisher_idx{p}.json")
    out = dict(n_done=len(shifts), n_pd=len(good), ref=stats(ref) if ref else None,
               shifts={str(s): v for s, v in shifts.items()})
    if good:
        arr = lambda f: np.array([f(v) for v in good])
        out["median"] = dict(sigma={k: float(np.nanmedian(arr(lambda v: v["sigma"][k]))) for k in PHYS},
                             max1d=float(np.median(arr(lambda v: v["max1d"]))),
                             D=float(np.nanmedian(arr(lambda v: v["D"]))),
                             rho90=float(np.nanmedian(arr(lambda v: v["rho90"]))))
        out["spread"] = dict(sigma={k: float(np.nanmax(x) / np.nanmin(x)) for k in PHYS
                                    if (x := arr(lambda v: v["sigma"][k])) is not None},
                             rho90=float(np.nanmax(arr(lambda v: v["rho90"])) / np.nanmin(arr(lambda v: v["rho90"]))))
    return out


def table(all_stats):
    head = ["idx", "a", "e0", "shifts (PD)"] + [f"σ {x} max/min" for x in PHYS] + \
           ["ρ_crit 90% median", "ρ_crit max/min", "ρ_crit best fit", "σ_m2 median / best fit"]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    sig = C.ovl.signal_array(C.GRID)
    for p, s in all_stats.items():
        row = sig[int(p)]
        cells = [p, f"{row[C.COL['a']]:+.1f}", f"{row[C.COL['e0']]:.1f}", f"{s['n_done']} ({s['n_pd']})"]
        if "median" in s:
            cells += [f"{s['spread']['sigma'][x]:.3g}" for x in PHYS]
            cells += [f"{s['median']['rho90']:.3g}", f"{s['spread']['rho90']:.3g}",
                      f"{s['ref']['rho90']:.3g}" if s["ref"] else "",
                      f"{s['median']['sigma']['m2'] / s['ref']['sigma']['m2']:.3g}" if s["ref"] else ""]
        else:
            cells += [""] * (len(head) - 4)
        lines.append("| " + " | ".join(cells) + " |")
    done = [s for s in all_stats.values() if "median" in s]
    if done:
        med = lambda f: f"{np.median([f(s) for s in done]):.3g}"
        lines.append("| median | | | | " + " | ".join(med(lambda s, x=x: s["spread"]["sigma"][x]) for x in PHYS)
                     + f" | {med(lambda s: s['median']['rho90'])} | {med(lambda s: s['spread']['rho90'])} | | |")
    note = (f"σ: marginal 13-parameter Fisher σ (Jacobi-rescaled inverse); max/min over the positive-definite shifts "
            f"of a point (1 = stable). ρ_crit 90% = 20·{D_CL:.3f}/D over the intrinsic set {', '.join(INTR)}, "
            f"b = the best-fit bias. Shifts: a ± 0.005, e0 ± 0.002 (3 × 3), shift 4 = the best fit.")
    return "# REL4_1 Fisher stability: 9 shifted Fishers per best fit\n\n" + note + "\n\n" + "\n".join(lines) + "\n"


def main():
    all_stats = {p: point_stats(p) for p in C.POINTS}
    (RES / "stability.json").write_text(json.dumps(all_stats, indent=1))
    text = table(all_stats)
    (RES / "stability.md").write_text(text)
    print(text)
    print(f"-> {RES / 'stability.md'}")


if __name__ == "__main__":
    main()
