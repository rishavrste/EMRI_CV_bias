"""GPU LM climbs of the 0PA + REL5_1 template (14 parameters: 9 physical + 5 coefficients) on one grid.

Arms (config.ARMS gives each arm's observation-time rungs):
    full    : one climb at T = config.T_FULL from the seed (results/seeds.json, make_seeds.py)
    ladder  : the T ladder config.LADDER; after "full" only if that ends below the 0PA overlap (or --arm ladder)
    reseed  : (--coeff-seed-from J) one climb at T_FULL, physical parameters at the injection, coefficients from
              point J's "full" fit
    <prior> : (--arm NAME, NAME in config.PRIOR_WIDTH) a climb with a Gaussian prior on the coefficients (prior.py):
              start config.PRIOR_START, centre config.PRIOR_CENTRE, width config.PRIOR_WIDTH, directions
              config.PRIOR_DIRS; "<prior>_ladder" if it ends below the 0PA overlap

    rung at T  -> results/{arm}/lm_T{T}_{label}.json
    last rung  -> results/{arm}/lm_{label}.json       label = idx4
Each JSON is rewritten after every accepted step (running = true), so a walltime kill leaves the latest point.
Run (GPU, from the grid folder):  python run_lm.py --points 4 [--arm prior_1]
"""
import argparse
import json
import time

import numpy as np

import config as C
from . import prior as PR
from . import starts as S
from .env import check_branch, write_json
from .lm import lm_climb
from .model import build_grid, build_point, evaluate, point_T_dt


def as_dict(names, vec):
    return dict(zip(names, map(float, vec)))


# --- one rung -------------------------------------------------------------------------
def make_prior(P, point, arm, theta0):
    """Build the arm's prior at theta0 (config.PRIOR_* of the arm without its "_ladder" suffix)."""
    base = arm.removesuffix("_ladder")              # "prior_1_ladder" uses prior_1's settings
    free = S.free_fit(point)                        # only for the drift diagnostic
    # F from the data Fisher at theta0; centre = the CPU fit's coefficients of block PRIOR_CENTRE ("free" or
    # "at_injection")
    return PR.build_prior(P, theta0, C.PRIOR_WIDTH[base], C.PRIOR_DIRS[base],
                          mu_c=S.cpu_coeffs(point, C.PRIOR_CENTRE[base]),
                          free_coeffs=None if free is None else [free["theta_final"][n] for n in C.DEV_SLOTS])


def header(Gd, point, arm, stem, start, theta0, first):
    sig_row = C.signal_row(point)
    return dict(grid=C.GRID, signal="1PA", template=C.TEMPLATE, arm=arm, stem=stem, start=start, point=point,
                a_inj=float(sig_row[C.COL["a"]]), e0_inj=float(sig_row[C.COL["e0"]]), params=C.FIT_PARAMS,
                chi2_spin=float(sig_row[C.COL["chi2"]]), gen=str(C.GEN), drop_dc=C.DROP_DC,
                tdi="2nd generation, AE", setup=C.SETUP, dt=Gd["dt"], T=Gd["T"],
                theta_inj={n: C.injected_value(sig_row, n) for n in C.FIT_PARAMS},
                theta_start=as_dict(C.FIT_PARAMS, theta0), start_eval=first)


def run_rung(Gd, point, theta0, arm, stem, start, prior=None):
    """LM climb at one point and one observation time, from theta0. prior: None, "build" (make_prior at theta0)
    or a prior dict; it is written to the output as "prior"."""
    names = C.FIT_PARAMS
    P = build_point(Gd, C.signal_row(point), names)       # signal, template, inner product, derivatives at this T
    tag = f"{arm} {stem} T={Gd['T']} {start} {C.point_label(point)}"
    path = C.OUT_ROOT / arm / f"{stem}_{C.point_label(point)}.json"
    t0 = time.time()
    if prior == "build":
        prior = make_prior(P, point, arm, theta0)

    first = evaluate(P, theta0)
    print(f"[START {tag}] O={first['overlap']:.12f} chi2={first['chi2']:.6e} rho_s={first['rho_s']:.6f}", flush=True)
    out = header(Gd, point, arm, stem, start, theta0, first)
    if prior is not None:
        out["prior"] = PR.to_record(prior)

    def checkpoint(cur, sigma, history):            # called by lm_climb after every accepted step
        write_json(path, dict(out, theta_current=as_dict(names, cur), sigma_current=as_dict(names, sigma),
                              history=history, running=True, seconds=time.time() - t0))

    theta, sigma, info, history = lm_climb(P, theta0, tag, on_iter=checkpoint, prior=prior)
    final = evaluate(P, theta)
    out.update(theta_final=as_dict(names, theta), final_eval=final, sigma_final=as_dict(names, sigma), info=info,
               history=history, running=False, seconds=time.time() - t0)
    write_json(path, out)
    print(f"[DONE {tag}] O {first['overlap']:.12f} -> {final['overlap']:.12f}  chi2 {first['chi2']:.6e} -> "
          f"{final['chi2']:.6e}  iters={info['n_iter']} accepted={info['n_accept']} stop={info['stop_reason']}  "
          f"{out['seconds']:.1f} s", flush=True)
    print("theta_final = " + ", ".join(f"{n}={v!r}" for n, v in out["theta_final"].items()), flush=True)
    print("bias        = " + ", ".join(f"{n}={out['theta_final'][n] - out['theta_inj'][n]:+.6g}" for n in C.PHYS),
          flush=True)
    return out


# --- arms -------------------------------------------------------------------------------
def free_gpu(xp):
    """Release the cached device memory of a grid that is no longer needed."""
    if xp.__name__ == "cupy":
        xp.get_default_memory_pool().free_all_blocks()


def climb_arm(xp, use_gpu, point, arm, theta=None, start="seed", prior=None):
    """The rungs of an arm, each from the previous rung's fit. prior="build" builds the prior at the first rung
    and keeps it for the others."""
    rungs = C.ARMS[arm]
    dt = point_T_dt(C.signal_row(point))[1]
    theta = S.seed(point) if theta is None else theta
    for k, t in enumerate(rungs):
        Gd = build_grid(xp, use_gpu, t, dt)                   # response and inner product for observation time t
        stem = "lm" if k == len(rungs) - 1 else f"lm_T{t:g}"  # only the last rung is the arm's result lm_idx{p}.json
        out = run_rung(Gd, point, theta, arm, stem, start, prior)
        if prior is not None:
            prior = PR.from_record(out["prior"])              # built at rung 1, then the same F, mu for every rung
        del Gd
        free_gpu(xp)
        theta = np.array([out["theta_final"][n] for n in C.FIT_PARAMS])   # next rung starts from this fit
        start = f"T{t:g}_final"
    return out


def climb_with_fallback(xp, use_gpu, point, arm, theta=None, start="seed", prior=None):
    """climb_arm(arm); then "<arm>_ladder" (or "ladder" for "full") from the same start if it failed or ended
    below the 0PA overlap."""
    floor = S.floor_overlap(point)                  # overlap of the 0PA best fit: a REL5_1 fit must beat it
    try:
        ov = climb_arm(xp, use_gpu, point, arm, theta, start, prior)["final_eval"]["overlap"]
    except Exception as exc:                                # noqa: BLE001  fall through to the ladder
        print(f"[FAIL {arm} {C.point_label(point)}] {type(exc).__name__}: {exc}", flush=True)
        ov = -1.0
    verdict = "worked" if ov >= floor else "did not work"
    print(f"[{arm} {C.point_label(point)}] O={ov:.12f} vs 0PA floor {floor:.12f}: {verdict}", flush=True)
    if ov < floor:
        ladder = "ladder" if arm == "full" else f"{arm}_ladder"
        climb_arm(xp, use_gpu, point, ladder, theta, start, prior)


def prior_point(xp, use_gpu, point, arm):
    """A prior arm at one point: start from config.PRIOR_START ("cpu_free" or "full"), build the prior there."""
    start = C.PRIOR_START[arm]
    climb_with_fallback(xp, use_gpu, point, arm, S.prior_start(point, start), start, "build")


def reseed(xp, use_gpu, points, src):
    """Reseed arm: injected physical parameters + the deviation coefficients of point src."""
    c = S.coeffs_from(src)
    for point in points:
        theta = S.seed(point)
        theta[len(C.PHYS):] = c
        print(f"[reseed {C.point_label(point)}] coefficients from {C.point_label(src)}: "
              + ", ".join(f"{n}={v:.6g}" for n, v in zip(C.DEV_SLOTS, c)), flush=True)
        out = climb_arm(xp, use_gpu, point, "reseed", theta, f"coeffs_{C.point_label(src)}")
        old = json.loads(S.lm_file("full", point).read_text())
        print(f"[reseed {C.point_label(point)}] O={out['final_eval']['overlap']:.12f} vs full "
              f"{old['final_eval']['overlap']:.12f}; m1 bias {out['theta_final']['m1'] - out['theta_inj']['m1']:+.4f} "
              f"vs full {old['theta_final']['m1'] - old['theta_inj']['m1']:+.4f}", flush=True)


def climb(xp, use_gpu, point, arm):
    """--arm dispatch: auto = full (+ ladder if needed), ladder = ladder only, anything else = a prior arm."""
    if arm == "auto":
        climb_with_fallback(xp, use_gpu, point, "full")
    elif arm == "ladder":
        climb_arm(xp, use_gpu, point, "ladder")
    else:
        prior_point(xp, use_gpu, point, arm)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", nargs="+", choices=C.POINTS, required=True)
    ap.add_argument("--arm", choices=("auto", "ladder") + tuple(C.PRIOR_WIDTH), default="auto",
                    help="auto: full, then the ladder if full ends below 0PA; ladder: the ladder only; "
                         "a prior arm of config.PRIOR_WIDTH")
    ap.add_argument("--coeff-seed-from", choices=C.POINTS, default=None,
                    help="reseed arm: take the deviation coefficients from this point's full fit")
    args = ap.parse_args()

    check_branch()
    xp, use_gpu = C.ovl.load_backend()
    if args.coeff_seed_from is not None:
        reseed(xp, use_gpu, args.points, args.coeff_seed_from)
        return
    for point in args.points:
        try:
            climb(xp, use_gpu, point, args.arm)
        except Exception as exc:                            # noqa: BLE001  keep the batch going
            print(f"[FAIL {C.point_label(point)}] {type(exc).__name__}: {exc}", flush=True)
