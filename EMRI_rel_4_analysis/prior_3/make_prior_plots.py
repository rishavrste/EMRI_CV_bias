"""prior_3: violin and critical-SNR plots of REL4_1 with the prior on two c-directions only (the two that shrink m1, m2, a, p0, e0 most)
(nD test: rho_crit(99%) >= 25), drawn by the shared rel5_lm plot code.

Step 1 writes one Fisher JSON per point, in the layout of EMRI_rel_4/results/fisher_at_best_refit:
    fisher       = refit data Fisher + prior Fisher
    fisher_data  = refit data Fisher
    fisher_prior = sum_k v_k v_k^T / (d sigma_u,k)^2 on the (c_p, c_e, c_Omphi, c_Omr) block, v_1, v_2 and sigma_u,k
                   from prior_scan.py (the two directions that shrink m1, m2, a, p0, e0 most), d = "used" (d_min of test "both",
                   or the smooth fit where there is none); all from
                   results/prior_dmin.json (prior_scan.py); prior centred on the fit, so theta and bias are the refit ones
  -> results/fisher_at_best_prior3_dmin/fisher_idx{p}.json

Step 2 runs rel5_lm.plots.violins, ../violin_spin.py and rel5_lm.plots.critical_snr for the case "prior3_dmin". The
EMRI_rel_4 config is used, with its output folders redirected to this folder, so nothing in EMRI_rel_4 is written:
  -> plots_prior3_dmin/bias_1D/violin_grid.png, per_param/   split violins, one y range per spin (left 0PA, right
                                                              REL4_1 + prior); zoom/: shared y zoomed to 0PA
     plots_prior3_dmin/critical_snr/...                       rho_crit maps of 0PA, 0PA + PN, REL4_1 + prior, ratios
Note: these shared plots use the intrinsic set m1, m2, a, p0, e0 (chi2 with 5 dof for nD), as in EMRI_rel_4/plots.

Run (login node, from EMRI_rel_4_analysis/prior_3):  python make_prior_plots.py     (after prior_scan.py)
"""
import os
import sys
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _setup  # noqa: F401,E402  (repo root and EMRI_rel_4 on the path)
import config as C  # noqa: E402

CASE = "prior3_dmin"
REFIT_DIR = C.OUT_ROOT / "fisher_at_best_refit"
DMIN_FILE = HERE / "results" / "prior_dmin.json"


def write_prior_fishers():
    """Refit Fisher + the d_min prior, one JSON per point, in this folder."""
    out_dir = HERE / "results" / f"fisher_at_best_{CASE}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {r["point"]: r for r in json.loads(DMIN_FILE.read_text())["points"]}
    for p in range(25):
        d = json.loads((REFIT_DIR / f"fisher_idx{p}.json").read_text())
        names = d["names"]
        r = rows[p]
        d_min = r["used"]["d"]                 # d_min (both), or the smooth fit where none
        F_data = np.asarray(d["fisher"])
        F_prior = np.zeros_like(F_data)
        i_dev = [names.index(n) for n in C.DEV_SLOTS]
        for v, s_u in zip(np.asarray(r["directions"]), r["sigma_u"]):   # prior on u_1, u_2 only
            F_prior[np.ix_(i_dev, i_dev)] += np.outer(v, v) / (d_min * s_u) ** 2
        d.update(case=CASE, arm="refit + prior", fisher=(F_data + F_prior).tolist(), fisher_data=F_data.tolist(),
                 fisher_prior=F_prior.tolist(), prior_d=d_min, prior_d_source=r["used"]["source"],
                 prior_sigma=[d_min * x for x in r["sigma_u"]], prior_directions=r["directions"],
                 prior_centre="refit best-fit c (u_k = v_k . c_fit)")
        d.pop("fisher_doubled_steps", None)     # data-only check, not meaningful with the prior added
        (out_dir / f"fisher_idx{p}.json").write_text(json.dumps(d))
    print(f"-> {out_dir}")


def redirect_config():
    """Point the EMRI_rel_4 config at this folder and register the case, before rel5_lm is imported."""
    C.HERE = HERE                                   # plots -> HERE / plots_prior3_dmin
    C.OUT_ROOT = HERE / "results"                   # REL4_1 Fishers -> HERE / results / fisher_at_best_prior3_dmin
    C.CASES = dict(C.CASES, **{CASE: ("refit",)})
    C.CASE_LABEL = dict(C.CASE_LABEL, **{CASE: "0PA + REL4_1 + prior_3 (2 directions, ρ_crit(99%) ≥ 25)"})
    C.CASE_TITLE = dict(C.CASE_TITLE, **{CASE: "refit fits, Gaussian prior on two c-directions (prior_3)"})
    os.environ["REL5_CASE"] = CASE


def main():
    write_prior_fishers()
    redirect_config()
    from rel5_lm.plots import critical_snr, violins
    import violin_spin                      # ../violin_spin.py: violins zoomed per spin group
    violins.main()
    violin_spin.main()
    critical_snr.main()


if __name__ == "__main__":
    main()
