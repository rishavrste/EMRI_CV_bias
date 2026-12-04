"""Data Fisher G and gradient g at the start of a prior arm (GPU), before any climb.

At the start theta0 (starts.prior_start, default the CPU free phase fit) of each point:
    G_ij = <d_i h|d_j h>,   g_i = <d_i h|s - h>      (SEF stable derivatives, T = config.T_FULL)
prior_scan.py reads these to find the degenerate coefficient directions and to predict, in the linear picture,
where the LM would go with each prior setting; the LM arm itself rebuilds G at its start (prior.build_prior).
    -> results/start_fisher/fisher_{label}.json

Run (GPU, from the grid folder):  python start_fisher.py --points 4 9 14 [--start cpu_free]
"""
import argparse

import config as C
from . import starts as S
from .env import check_branch, write_json
from .lm import fisher_and_gradient
from .model import build_grid, build_point, evaluate, point_T_dt

OUT = C.OUT_ROOT / "start_fisher"


def run(Gd, point, how):
    theta = S.prior_start(point, how)
    P = build_point(Gd, C.signal_row(point), C.FIT_PARAMS)
    ev = evaluate(P, theta)
    dH, deltas = P["derivs"](theta, None)
    G, g = fisher_and_gradient(P, dH, P["residual"](P["make_h"](theta)))
    row = C.signal_row(point)
    print(f"[start {how} {C.point_label(point)}] O={ev['overlap']:.12f} chi2={ev['chi2']:.6e} rho_s={ev['rho_s']:.6f}",
          flush=True)
    write_json(OUT / f"fisher_{C.point_label(point)}.json",
               dict(point=point, start=how, names=C.FIT_PARAMS, theta_start=theta.tolist(),
                    theta_inj=[C.injected_value(row, n) for n in C.FIT_PARAMS], start_eval=ev,
                    fisher=G.tolist(), gradient=g.tolist(), deltas={n: float(v) for n, v in deltas.items()}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", nargs="+", choices=C.POINTS, required=True)
    ap.add_argument("--start", choices=("cpu_free", "full"), default="cpu_free",
                    help="cpu_free: the CPU free phase fit; full: the finished free LM fit")
    args = ap.parse_args()
    check_branch()
    xp, use_gpu = C.ovl.load_backend()
    Gd = build_grid(xp, use_gpu, C.T_FULL, point_T_dt(C.signal_row(args.points[0]))[1])
    for point in args.points:
        try:
            run(Gd, point, args.start)
        except Exception as exc:                            # noqa: BLE001  keep the batch going
            print(f"[FAIL {C.point_label(point)}] {type(exc).__name__}: {exc}", flush=True)
