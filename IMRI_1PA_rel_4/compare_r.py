"""r = |b_1PA| / |b_dev| per physical parameter, from the phase_fit.py results (2PA signal, 1PA template).

    b_dev   the shift of the "free" fit (1PA + 1PA-relative rel_4 deviation) from the injection
    b_1PA   the reference bias of the plain 1PA template, two choices:
              cpu  the "1pa" fit of the same phase_fit.py run (same method)
              gpu  the SK_files LM 1PA-vs-2PA best fit (data/recovered/lm, waveform likelihood, chi2 free)
r >= 1: the deviation fit lands at least as close to the injection as plain 1PA. Deviation coefficients excluded.
Prints copy-ready tables. Run:  python compare_r.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SK_FILES = Path("/scratch/e1583490/SK_files")
P5 = ["m1", "m2", "a", "p0", "e0"]
A = [-0.9, -0.5, 0.0, 0.5, 0.9]


def load(p):
    return json.loads((RES / f"phase_fit_IMRI_idx{p}.json").read_text())


def gpu_bias(p, inj):
    """b_1PA from the SK_files LM 1PA fit (columns as overlap.COL)."""
    sys.path.insert(0, str(SK_FILES))
    import overlap as ovl
    row = np.load(SK_FILES / "data/recovered/lm/recovered_parameter_array_IMRI_1pa.npy")[p]
    return np.array([row[ovl.COL[k]] - inj[k] for k in P5])


def table(ref):
    print(f"\n=== IMRI, reference b_1PA = {ref} | r for {' '.join(P5)} | rms dPhi_phi: 1pa / free | chi2 shift 1pa / free | c_p c_e c_Omphi c_Omr")
    n_pass, fails = 0, {k: 0 for k in P5}
    for p in range(25):
        d = load(p)
        inj, one, free = d["injection"], d["1pa"], d["free"]
        b1 = np.array([one["shift"][k] for k in P5]) if ref == "cpu" else gpu_bias(p, inj)
        bd = np.array([free["shift"][k] for k in P5])
        r = np.abs(b1) / np.abs(bd)
        n_pass += int(np.all(r >= 1))
        for k, name in enumerate(P5):
            fails[name] += int(r[k] < 1)
        print(f"idx{p:<2d} ({A[p % 5]:+.1f}, {0.1 * (p // 5 + 1):.1f}) | " + " ".join(f"{x:8.3g}" for x in r)
              + f" | {one['final']['rms_phi']:.1e} / {free['final']['rms_phi']:.1e}"
              + f" | {one['shift']['chi2']:+.2e} / {free['shift']['chi2']:+.2e} | "
              + " ".join(f"{x:+.4g}" for x in free["coeffs"]))
    print(f"all five r >= 1: {n_pass}/25;  r < 1 per parameter: " + ", ".join(f"{k} {v}" for k, v in fails.items()))


if __name__ == "__main__":
    for ref in ("cpu", "gpu"):
        table(ref)
