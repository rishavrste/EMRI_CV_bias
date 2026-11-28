"""Checks of the SVD basis (CPU, a minute).

    1. f = 0 basis    svd_forms.build_basis(0) equals check_models/fit_forms.build_basis() (first four vectors)
    2. stored results svd_forms.build_basis gives the singular values stored in results/rates_svd.json, and the
                      rate fit at two tracks reproduces the stored coefficients up to sign (an SVD fixes each
                      vector's sign arbitrarily, and it can differ between machines) and the stored remainders

Run (from this folder):  python check_svd_basis.py > logs/check_svd_basis.log
"""
import json
import sys

import numpy as np

import svd_forms as SF
from svd_forms import V

sys.path.insert(0, str(SF.HERE.parent / "check_models"))
RESULTS = []


def report(name, ok, detail):
    RESULTS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def check_f0():
    import fit_forms
    ref, _, _ = fit_forms.build_basis()
    ours, _ = SF.build_basis(0.0)
    err = np.max(np.abs(ours[:4] - ref[:4]))
    report("f = 0 basis", err < 1e-10, f"max |svd_forms - fit_forms| = {err:.2e}")


def check_stored():
    stored = json.loads((SF.RES / "rates_svd.json").read_text())
    bases = {}
    worst_sv = 0.0
    for f in SF.F_LEVELS:
        beta, sv = SF.build_basis(f)
        bases[f] = beta
        worst_sv = max(worst_sv, np.max(np.abs(sv - np.array(stored["singular_values"][str(f)]))))
    report("singular values", worst_sv < 1e-12, f"max |new - stored| = {worst_sv:.2e}")
    forms = SF.svd_forms(bases)
    worst = worst_rel = 0.0
    for key in ("EMRI_4", "IMRI_0"):
        grid, i = key.split("_")
        tr = V.load_track(grid, int(i))
        v, S, target = V.track_inputs(tr, need_0pa=False)
        for name in ("SVDf0.0_4", "SVDf0.5_5", "SVDf1.0_6"):
            x, rel = V.fit(forms[name], S["lead"], v, target)
            ref = stored["points"][key][name]
            worst = max(worst, np.max(np.abs(np.abs(x) - np.abs(ref["x"])) / np.maximum(np.abs(ref["x"]), 1e-12)))
            worst_rel = max(worst_rel, np.max(np.abs(rel - np.array(ref["rel"]))))
    report("stored coefficients", worst < 1e-8 and worst_rel < 1e-10,
           f"max relative difference of |x| = {worst:.2e}, of the remainders = {worst_rel:.2e}")


def main():
    check_f0()
    check_stored()
    print(f"{sum(RESULTS)}/{len(RESULTS)} pass", flush=True)


if __name__ == "__main__":
    main()
