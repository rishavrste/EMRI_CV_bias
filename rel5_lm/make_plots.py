"""All plots and tables of one grid, from its LM fits and Fishers (CPU, a few minutes).

    python make_plots.py                   every per-case plot for REL5_CASE / --case (default free) -> plots{_case}/
    python make_plots.py --case combined   the same for the combined case (EMRI)                 -> plots_combined/
    python make_plots.py --only fit_maps violins           a subset of the per-case plots
    python make_plots.py --compare         config.COMPARE_CASES side by side                     -> plots_compare/
    python make_plots.py --arms            per-point r and 1 - O of every arm case (no Fisher)  -> plots/tables/

Per-case plots (rel5_lm/plots/):
    fit_maps           1 - O of 0PA, PN, REL5_1 and the gains; fitted coefficients; worst / best r vs 0PA and PN
    r_sigma_table      r = |b_0PA| / |b_REL5| and sigma_REL5 / sigma_0PA, point x parameter (+ markdown)
    overall_r          one overall r per point (geometric mean; 0PA-Fisher metric)
    critical_snr       rho_crit nD and 1D, 90 and 99 % CL, the three templates and the REL5_1 ratios
    extra_dof          sigma growth vs bias reduction, conditioning, coefficient correlations
    violins            1D bias as split violins (0PA left, REL5_1 right)
    comparison_table   per point: 1 - O, rho_crit, worst 1D b/sigma, intrinsic biases, all three templates
"""
import argparse
import importlib
import os

PER_CASE = ("fit_maps", "r_sigma_table", "overall_r", "critical_snr", "extra_dof", "violins", "comparison_table")


def run(module):
    print(f"== {module}", flush=True)
    importlib.import_module(f"rel5_lm.plots.{module}").main()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default=None, help="REL5_1 case (cases.py); default REL5_CASE or free")
    ap.add_argument("--only", nargs="+", choices=PER_CASE, default=None)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--arms", action="store_true")
    args = ap.parse_args()
    if args.case:
        os.environ["REL5_CASE"] = args.case            # read once, when rel5_lm.cases is first imported
    if args.compare:
        run("compare_cases")
    elif args.arms:
        run("prior_table")
    else:
        for module in args.only or PER_CASE:
            run(module)
