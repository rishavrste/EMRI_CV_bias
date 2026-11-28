"""Fisher stability test at the REL4_1 best fits: the 13-parameter Fisher at 9 points around each best fit.

As SK_files/data/fishers/fisher_grid_optimized_shifts_*.py: a and e0 of the best fit shifted on a 3 x 3 grid,
    da in (-0.005, 0, +0.005),  de in (-0.002, 0, +0.002),   shift s = 3 i_a + i_e  (shift 4 = the best fit),
every other parameter (m1, m2, p0, sky, phases, c_p, c_e, c_Omphi, c_Omr) at the best fit. The Fisher itself is the
one of EMRI_rel_4 (rel5_lm/fisher_at_best.py): SEF stable derivatives, DER_ORDER 6, Ndelta 12, signal SNR 20, T 2.5 yr,
the step search redone at every shift; no doubled-step repeat. Best fit: case "free" of EMRI_rel_4 (results/full).
Not done here: SK_files rescales the distance to SNR 20 at every shift; here the inner product is the one of the
fit (the signal's SNR 20), the template SNR at the shifted point is stored as rho_h.
    -> results/shift_{s}/fisher_idx{p}.json

Run (GPU, from this folder):  python shifted_fishers.py --points 0 1 2 [--shifts 0 4 8]
"""
import _setup  # noqa: F401
import argparse
from pathlib import Path

import numpy as np

import config as C                                      # EMRI_rel_4/config.py
from rel5_lm.env import check_branch, write_json
from rel5_lm.fisher_at_best import bias_vector, fisher_at, load_best_fit
from rel5_lm.model import build_grid, build_point, evaluate, point_T_dt

OUT = Path(__file__).resolve().parent / "results"
DA = (-0.005, 0.0, 0.005)
DE = (-0.002, 0.0, 0.002)
SHIFTS = [(da, de) for da in DA for de in DE]
A_LIM, E_LIM = (-0.999, 0.999), (0.001, 0.99)
CASE = "free"


def out_file(shift, point):
    return OUT / f"shift_{shift}" / f"fisher_{C.point_label(point)}.json"


def shifted(theta, da, de):
    th = np.array(theta, dtype=float)
    ia, ie = C.FIT_PARAMS.index("a"), C.FIT_PARAMS.index("e0")
    th[ia] = np.clip(th[ia] + da, *A_LIM)
    th[ie] = np.clip(th[ie] + de, *E_LIM)
    return th


def run(Gd, point, shifts):
    arm, fit = load_best_fit(point, CASE)
    theta_best = np.array([(fit.get("theta_final") or fit["theta_current"])[n] for n in C.FIT_PARAMS])
    P = build_point(Gd, C.signal_row(point), C.FIT_PARAMS)
    for s in shifts:
        if out_file(s, point).exists():
            print(f"[{C.point_label(point)} shift {s}] done already, skipped", flush=True)
            continue
        da, de = SHIFTS[s]
        theta = shifted(theta_best, da, de)
        ev = evaluate(P, theta)
        G, deltas = fisher_at(P, theta, None)
        print(f"[{C.point_label(point)} shift {s}] da={da:+.3f} de={de:+.3f} O={ev['overlap']:.10f} "
              f"rho_h={ev['rho_h']:.4f}", flush=True)
        write_json(out_file(s, point), dict(
            point=point, case=CASE, arm=arm, shift=s, da=da, de=de, names=C.FIT_PARAMS,
            theta_best=theta_best.tolist(), theta=theta.tolist(), bias=bias_vector(point, theta_best),
            final_eval=ev, fisher=G.tolist(), deltas={n: float(v) for n, v in deltas.items()},
            der_order=C.DER_ORDER, ndelta=C.NDELTA))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", nargs="+", choices=C.POINTS, required=True)
    ap.add_argument("--shifts", nargs="+", type=int, choices=range(len(SHIFTS)), default=list(range(len(SHIFTS))))
    args = ap.parse_args()
    check_branch()
    xp, use_gpu = C.ovl.load_backend()
    Gd = build_grid(xp, use_gpu, C.T_FULL, point_T_dt(C.signal_row(args.points[0]))[1])
    for point in args.points:
        try:
            run(Gd, point, args.shifts)
        except Exception as exc:                            # noqa: BLE001  keep the batch going
            print(f"[FAIL {C.point_label(point)}] {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
