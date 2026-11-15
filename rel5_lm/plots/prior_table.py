"""Every arm case of config.CASES per point, straight from the LM fits (no Fisher needed): 1 - O and
r = |b_0PA| / |b_case| in the intrinsic five (r > 1: the case's best fit is closer to the injection than 0PA).
A case's fit at a point is the highest-overlap finished fit among its arms; a point without one shows "–".
0PA best fits: config.OLD_BEST_FITS.   -> plots/tables/prior_arms.md

Run (from the grid folder):  python make_plots.py [--case CASE]
"""
import json

import numpy as np

import config as C
from .common import out_file

INTRINSIC = ("m1", "m2", "a", "p0", "e0")
ARMS = {case + (f" ({C.PRIOR_TEXT[case]})" if case in C.PRIOR_TEXT else ""): arms for case, arms in C.CASES.items()}


def finished(path):
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    return d if d.get("final_eval") and not d.get("running") else None


def best_fit(dirs, point):
    fits = [finished(C.OUT_ROOT / d / f"lm_{C.point_label(point)}.json") for d in dirs]
    fits = [f for f in fits if f]
    return max(fits, key=lambda f: f["final_eval"]["overlap"]) if fits else None


def r_values(theta, inj, b0):
    return [abs(b0[n]) / abs(theta[n] - inj[n]) for n in INTRINSIC]


def point_rows(point, old):
    z = old[point]
    inj = z["theta_inj"]
    b0 = {n: z["theta_final"][n] - inj[n] for n in INTRINSIC}
    head = f"| idx{point} | {z['a_inj']:+.1f} | {z['e0_inj']:.1f} |"
    rows = [f"{head} 0PA | {1 - z['final_eval']['overlap']:.2e} |" + " |" * 6]
    stats = {}
    for arm, dirs in ARMS.items():
        f = best_fit(dirs, point)
        if f is None:
            rows.append(f"{head} {arm} | – |" + " – |" * 6)
            continue
        r = r_values(f["theta_final"], inj, b0)
        stats[arm] = r
        cells = " | ".join(f"**{v:.2f}**" if v < 1 else f"{v:.2f}" for v in r)
        rows.append(f"{head} {arm} | {1 - f['final_eval']['overlap']:.2e} | {cells} | {min(r):.2f} |")
    return rows, stats


def summary_rows(all_stats):
    rows = []
    for arm in ARMS:
        R = np.array([s[arm] for s in all_stats if arm in s])
        if not len(R):                                      # an arm case with no finished fit yet
            continue
        med = " | ".join(f"{v:.2f}" for v in np.median(R, axis=0))
        cnt = " | ".join(f"{int(c)}/{len(R)}" for c in (R >= 1).sum(axis=0))
        rows.append(f"| median | | | {arm} | | {med} | {np.median(R.min(axis=1)):.2f} |")
        rows.append(f"| r ≥ 1 | | | {arm} | | {cnt} | {int((R.min(axis=1) >= 1).sum())}/{len(R)} |")
    return rows


def main():
    old = json.loads(C.OLD_BEST_FITS.read_text())["0pa"]
    lines = ["r = |θ_0PA − θ_inj| / |θ_arm − θ_inj|  (r > 1: closer than 0PA; **bold** = r < 1)", "",
             "| point | a | e0 | arm | 1 − O | m1 | m2 | a | p0 | e0 | min r |", "|---" * 11 + "|"]
    all_stats = []
    for point in C.POINTS:
        rows, stats = point_rows(point, old)
        lines += rows
        all_stats.append(stats)
    lines += summary_rows(all_stats)
    text = "\n".join(lines) + "\n"
    out = out_file("tables", "prior_arms.md")
    out.write_text(text)
    print(text)
    print(f"-> {out}")

