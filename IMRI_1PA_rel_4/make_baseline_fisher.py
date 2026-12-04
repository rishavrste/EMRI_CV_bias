"""Fisher of the plain 1PA template at its best fit (the reference for r, sigma ratios and the critical SNR), GPU.

At each point: the SK_files 1PA best fit (results/baseline_1pa.json, make_baseline.py), the 10 physical parameters
config.PHYS (chi2 included, as fitted there), the deviation coefficients held at 0 (= plain 1PA exactly, checked by
check_model.py). Same stack as rel5_lm/fisher_at_best.py: SEF stable derivatives, 2nd-generation TDI A + E, DC bin
dropped, signal SNR 20, T = config.T_FULL; repeated with SEF's steps doubled.
    -> results/baseline_fisher/1pa/fisher_idx{p}.json  (the layout rel5_lm/make_summary.py and plots/ read)

Run (GPU, from this folder):  python make_baseline_fisher.py --points 0 1 2 > logs/baseline_fisher.log
"""
import argparse
import json

import numpy as np

import _setup  # noqa: F401  (repo root on sys.path)
import config as C
from rel5_lm.env import check_branch, write_json
from rel5_lm.fisher_at_best import PHASES, fisher_at, wrap_phase
from rel5_lm.make_summary import covariance, jacobi
from rel5_lm.model import build_grid, build_point, evaluate, point_T_dt

NAMES = list(C.PHYS)                       # no coefficients: they stay at C.DEV_INJ = 0
REF_TAG = "1pa"


def out_path(point):
    return C.OLD_FISHERS / REF_TAG / f"fisher_idx{point}.json"


def bias(theta, theta_inj):
    """best fit - injection, phases wrapped."""
    return [wrap_phase(t - i) if n in PHASES else float(t - i) for n, t, i in zip(NAMES, theta, theta_inj)]


def run(Gd, point, base):
    rec = base[point]
    theta = np.array([rec["theta_final"][n] for n in NAMES])
    theta_inj = np.array([rec["theta_inj"][n] for n in NAMES])
    P = build_point(Gd, C.signal_row(point), NAMES)
    ev = evaluate(P, theta)
    G, deltas = fisher_at(P, theta, None)
    G2, _ = fisher_at(P, theta, {n: 2.0 * float(v) for n, v in deltas.items()})
    sigma = np.sqrt(np.abs(np.diag(covariance(G))))
    print(f"[1pa idx{point}] O={ev['overlap']:.12f} (baseline {rec['final_eval']['overlap']:.12f}) "
          f"rho_s={ev['rho_s']:.6f} cond={np.linalg.cond(jacobi(G)[0]):.2e}", flush=True)
    write_json(out_path(point), dict(
        grid=C.GRID, template=REF_TAG, point=point, signal=C.SIGNAL_NAME, best_from=str(C.SK_1PA_FIT),
        setup=C.SETUP, drop_dc=C.DROP_DC, tdi="2nd generation, AE", T=C.T_FULL, dt=Gd["dt"], names=NAMES,
        theta=theta.tolist(), theta_inj=theta_inj.tolist(), bias=bias(theta, theta_inj), sigma=sigma.tolist(),
        fisher=G.tolist(), fisher_doubled_steps=G2.tolist(), final_eval=ev, stored_eval=rec["final_eval"],
        deltas={n: float(v) for n, v in deltas.items()}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", nargs="+", choices=C.POINTS, default=list(C.POINTS))
    args = ap.parse_args()
    check_branch()
    base = json.loads(C.OLD_BEST_FITS.read_text())[REF_TAG]
    xp, use_gpu = C.ovl.load_backend()
    Gd = build_grid(xp, use_gpu, C.T_FULL, point_T_dt(C.signal_row(args.points[0]))[1])
    for point in args.points:
        try:
            run(Gd, point, base)
        except Exception as exc:                            # noqa: BLE001  keep the batch going
            print(f"[FAIL idx{point}] {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
