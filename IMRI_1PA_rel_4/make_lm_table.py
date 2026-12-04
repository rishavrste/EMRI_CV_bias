"""Copy-ready table of the GPU LM fits (2PA signal, 1PA + 1PA_REL4 template) against the 1PA reference.

Per point: the best finished arm ("full", "ladder", "from_1pa" or "from_cpu", highest overlap; running files skipped), its overlap and
1 - O against the 1PA floor (results/baseline_1pa.json), r = |b_1PA| / |b_dev| for m1, m2, a, p0, e0, chi2
(b_1PA: the SK_files LM 1PA fit; b_dev: the deviation fit, both from the injection), and the coefficients.
r >= 1: the deviation fit lands at least as close to the injection. Deviation coefficients excluded from r.
Run:  python make_lm_table.py
"""
import json

import numpy as np

import config as C

R_PARAMS = ["m1", "m2", "a", "p0", "e0", "chi2"]


def finished(arm, p):
    f = C.OUT_ROOT / arm / f"lm_idx{p}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return None if d.get("running") else d


def best_fit(p):
    """(arm, record) of the highest-overlap finished arm, or (None, None)."""
    fits = [(a, d) for a in ("full", "ladder", "from_1pa", "from_cpu") if (d := finished(a, p)) is not None]
    return max(fits, key=lambda x: x[1]["final_eval"]["overlap"]) if fits else (None, None)


def main():
    base = json.loads(C.OLD_BEST_FITS.read_text())["1pa"]
    print("idx  (a, e0)      | arm    | 1-O dev    1-O 1PA    gain  | r: " + " ".join(f"{n:>8s}" for n in R_PARAMS)
          + " | c_p c_e c_Omphi c_Omr")
    n_done = n_beat = n_r = 0
    for p in C.POINTS:
        arm, d = best_fit(p)
        a, e0 = C.signal_row(p)[C.COL["a"]], C.signal_row(p)[C.COL["e0"]]
        if d is None:
            print(f"idx{p:<2s} ({a:+.1f}, {e0:.1f}) | not finished")
            continue
        b = base[p]
        mm_dev, mm_1pa = 1 - d["final_eval"]["overlap"], 1 - b["final_eval"]["overlap"]
        b1 = np.array([b["theta_final"][n] - b["theta_inj"][n] for n in R_PARAMS])
        bd = np.array([d["theta_final"][n] - d["theta_inj"][n] for n in R_PARAMS])
        r = np.abs(b1) / np.abs(bd)
        n_done += 1
        n_beat += int(mm_dev <= mm_1pa)
        n_r += int(np.all(r[:5] >= 1))
        print(f"idx{p:<2s} ({a:+.1f}, {e0:.1f}) | {arm:8s} | {mm_dev:.3e}  {mm_1pa:.3e}  {mm_1pa / mm_dev:6.3g} | "
              + " ".join(f"{x:8.3g}" for x in r) + " | "
              + " ".join(f"{d['theta_final'][n]:+.4g}" for n in C.DEV_SLOTS))
    print(f"finished {n_done}/25; deviation fit at or above the 1PA overlap {n_beat}/{n_done}; "
          f"all five of m1, m2, a, p0, e0 with r >= 1: {n_r}/{n_done}")


if __name__ == "__main__":
    main()
