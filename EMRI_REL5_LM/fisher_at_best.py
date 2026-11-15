"""14-parameter Fisher (9 physical + 5 REL5_1 coefficients) at the best fit of each EMRI point for one case
(config.CASES): signal SNR 20, T = 2.5 yr, SEF stable derivatives.

    free       : the higher-overlap of the "full" and "ladder" arms (no point needed the ladder)
    prior_1 : "prior_1" / "prior_1_ladder"  (k = 0.1 in every coefficient direction)
For a prior case the fit's own prior F (run_lm.build_prior, fixed over the arm) is added:
    fisher = fisher_data + fisher_prior,   used downstream for sigma, bias/sigma and the critical SNR.
A fit still running is taken at its latest point. Each Fisher is repeated with SEF's steps doubled, to
show how far the near-singular Gamma depends on the derivative step.
    -> results/fisher_at_best{_case}/fisher_{label}.json

Run (GPU):  python fisher_at_best.py --case prior_1 --points 0 1 2
"""
import argparse
import json

import numpy as np

import config as C
from lm import fisher_and_gradient
from model import build_grid, build_point, evaluate, point_T_dt
from run_lm import check_branch

PHASES = ("Phi_phi0", "Phi_r0")


def wrap_phase(x):
    """x mapped into (-pi, pi]."""
    return float(np.pi - np.mod(np.pi - x, 2.0 * np.pi))


def fit_overlap(fit):
    return (fit.get("final_eval") or fit["history"][-1])["overlap"]


def load_best_fit(point, case):
    """(arm, fit JSON) with the highest overlap among the case's arms that have a final-rung file."""
    fits = [(arm, json.loads(p.read_text())) for arm in C.CASES[case]
            if (p := C.OUT_ROOT / arm / f"lm_{C.point_label(point)}.json").exists()]
    return max(fits, key=lambda af: fit_overlap(af[1]))


def bias_vector(point, theta):
    sig_row = C.signal_row(point)
    b = [t - C.injected_value(sig_row, n) for n, t in zip(C.FIT_PARAMS, theta)]
    return [wrap_phase(v) if n in PHASES else float(v) for n, v in zip(C.FIT_PARAMS, b)]


def fisher_at(P, theta, deltas):
    dH, used = P["derivs"](theta, deltas)
    G, _ = fisher_and_gradient(P, dH, P["residual"](P["make_h"](theta)))
    return G, used


def prior_fisher(fit):
    """The fit's prior F (zero without a prior), in C.FIT_PARAMS order."""
    if not fit.get("prior"):
        return np.zeros((len(C.FIT_PARAMS), len(C.FIT_PARAMS)))
    assert fit["params"] == C.FIT_PARAMS, fit["params"]
    return np.asarray(fit["prior"]["F"])


def run(Gd, point, case):
    arm, fit = load_best_fit(point, case)
    source = fit.get("theta_final") or fit["theta_current"]
    theta = np.array([source[n] for n in C.FIT_PARAMS])
    P = build_point(Gd, C.signal_row(point), C.FIT_PARAMS)
    ev = evaluate(P, theta)
    G, deltas = fisher_at(P, theta, None)
    doubled = {n: 2.0 * float(v) for n, v in deltas.items()}
    G2, _ = fisher_at(P, theta, doubled)
    F = prior_fisher(fit)
    print(f"[{arm} {C.point_label(point)}] O={ev['overlap']:.10f} rho_s={ev['rho_s']:.6f} "
          f"running={fit.get('running')}", flush=True)
    out_dir = C.fisher_dir(case)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = dict(point=point, case=case, arm=arm, running=bool(fit.get("running")), names=C.FIT_PARAMS,
               theta=theta.tolist(), bias=bias_vector(point, theta), final_eval=ev, fisher=(G + F).tolist(),
               fisher_data=G.tolist(), fisher_prior=F.tolist(), fisher_doubled_steps=(G2 + F).tolist(),
               deltas={n: float(v) for n, v in deltas.items()})
    (out_dir / f"fisher_{C.point_label(point)}.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", nargs="+", choices=C.POINTS, required=True)
    ap.add_argument("--case", choices=tuple(C.CASES), default="free")
    args = ap.parse_args()
    check_branch()
    xp, use_gpu = C.ovl.load_backend()
    Gd = build_grid(xp, use_gpu, C.T_FULL, point_T_dt(C.signal_row(args.points[0]))[1])
    for point in args.points:
        try:
            run(Gd, point, args.case)
        except Exception as exc:                            # noqa: BLE001  keep the batch going
            print(f"[FAIL {C.point_label(point)}] {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
