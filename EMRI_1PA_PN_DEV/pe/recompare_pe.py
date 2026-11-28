"""PE vs Fisher again, from the stored PARIS samples, with the Fishers now in results/fisher_at_best.

The samples are not touched (pe_results.npz is the sampler's output). The Fisher side of pe_summary.json is
recomputed with pe_sampling.summarise, against the Fisher in --fisher-dir (default config.FISHER_DIR, the
StableEMRIFisher m2-fixed ones, job 725301). The old summary is kept once as pe_summary_m2bug.json.
Also written: the prior half-width of each parameter in units of the new Fisher sigma (the box was set
from the old Fisher), so a box that is now narrow shows.

    python recompare_pe.py                                # every run folder in results/pe
    python recompare_pe.py --runs 0pa_idx22 --fisher-dir ../results/fisher_at_best_m2bug_check --dry-run
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from pe_sampling import C, PE_DIR, fisher_cov, print_summary, summarise

KEEP = ("grid", "template", "point", "setup", "drop_dc", "tdi", "T", "dt", "best_eval", "psr", "phase_psr",
        "n_seed", "stop_dlogz", "min_ess", "bounds_lo", "bounds_hi")


def run_dirs(names):
    dirs = [PE_DIR / n for n in names] if names else sorted(d for d in PE_DIR.iterdir() if d.is_dir())
    return [d for d in dirs if (d / "pe_results.npz").exists()]


def fisher_for(fisher_dir, template, point, names):
    f = json.loads((fisher_dir / template / f"fisher_{C.point_label(point)}.json").read_text())
    assert f["names"] == names, (f["names"], names)
    return fisher_cov(f["fisher"])


def prior_over_sigma(old, cov):
    """Prior box half-width (each side of the best fit) in units of the Fisher sigma used now."""
    theta, sig = np.asarray(old["theta_best"]), np.sqrt(np.diag(cov))
    lo, hi = np.asarray(old["bounds_lo"]), np.asarray(old["bounds_hi"])
    return ((theta - lo) / sig).tolist(), ((hi - theta) / sig).tolist()


def recompare(run_dir, fisher_dir, dry_run):
    old_file, keep_file = run_dir / "pe_summary.json", run_dir / "pe_summary_m2bug.json"
    old = json.loads((keep_file if keep_file.exists() else old_file).read_text())
    d = np.load(run_dir / "pe_results.npz")
    names = [str(n) for n in d["names"]]
    cov = fisher_for(fisher_dir, old["template"], str(old["point"]), names)
    S = summarise(names, d["theta_best"], d["theta_inj"], cov, d["samples"], d["weights"], d["lnL"],
                  old["lnL_best"])
    below, above = prior_over_sigma(old, cov)
    print_summary(run_dir.name, S)
    print("  prior half-width / sigma_F (low, high): " + ", ".join(
        f"{n} {a:.1f},{b:.1f}" for n, a, b in zip(names, below, above)), flush=True)
    if dry_run:
        return S
    if not keep_file.exists():
        shutil.copy2(old_file, keep_file)
    out = {k: old[k] for k in KEEP if k in old}
    out.update(S, fisher_from=str(fisher_dir), prior_below_over_sigma_f=below, prior_above_over_sigma_f=above)
    old_file.write_text(json.dumps(out, indent=1))
    print(f"-> {old_file}")
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], help="run folders in results/pe (default all)")
    ap.add_argument("--fisher-dir", type=Path, default=C.FISHER_DIR)
    ap.add_argument("--dry-run", action="store_true", help="print only, write nothing")
    args = ap.parse_args()
    for run_dir in run_dirs(args.runs):
        recompare(run_dir, args.fisher_dir.resolve(), args.dry_run)


if __name__ == "__main__":
    main()
