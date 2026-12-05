"""GPU LM climbs of the 0PA + TK4 template on one grid (9 physical parameters + the 4 TK4 coefficients).

Arms and rungs
--------------
An arm is a list of observation times T (config.ARMS), its rungs: the climb runs at the first T, and each later rung
starts from the previous rung's result.

    full     one climb at T = config.T_FULL from the seed (results/seeds/, seeds.py)
    ladder   the T ladder config.LADDER, from the seed. Runs only if "full" fails or ends below the 0PA overlap
             (the deviation is nested at 0, so a fit below 0PA is a failed climb), or with --arm ladder.

Output
------
    each rung   -> results/{arm}/lm_T{T}_{label}.json      label = idx4
    last rung   -> results/{arm}/lm_{label}.json           (the arm's result)
Each JSON is rewritten after every accepted step (running = true), so a walltime kill leaves the latest point.

Run (GPU, from the grid folder):  python run_lm.py --points 4 [--arm ladder]
"""
import argparse
import time

import numpy as np

import config as C
from . import starts as S
from .env import check_branch, write_json
from .lm import lm_climb
from .model import build_grid, build_point, evaluate, point_T_dt


def as_dict(names, vec):
    return dict(zip(names, map(float, vec)))


def run_rung(Gd, point, theta0, arm, stem, start):
    """LM climb from theta0 at the observation time of Gd -> results/{arm}/{stem}_{label}.json.
    start is a label for where theta0 came from (stored in the JSON)."""
    names = C.FIT_PARAMS
    label = C.point_label(point)
    sig_row = C.signal_row(point)
    P = build_point(Gd, sig_row, names)                   # signal, template, inner product, derivatives at this T
    tag = f"{arm} {stem} T={Gd['T']} {start} {label}"
    path = C.OUT_ROOT / arm / f"{stem}_{label}.json"
    t0 = time.time()

    first = evaluate(P, theta0)
    print(f"[START {tag}] O={first['overlap']:.12f} chi2={first['chi2']:.6e} rho_s={first['rho_s']:.6f}", flush=True)
    out = dict(grid=C.GRID, signal="1PA", template=C.TEMPLATE, arm=arm, stem=stem, start=start, point=point,
               a_inj=float(sig_row[C.COL["a"]]), e0_inj=float(sig_row[C.COL["e0"]]), params=C.FIT_PARAMS,
               chi2_spin=float(sig_row[C.COL["chi2"]]), gen=str(C.GEN), drop_dc=C.DROP_DC,
               tdi="2nd generation, AE", setup=C.SETUP, dt=Gd["dt"], T=Gd["T"],
               theta_inj={n: C.injected_value(sig_row, n) for n in C.FIT_PARAMS},
               theta_start=as_dict(names, theta0), start_eval=first)

    def checkpoint(cur, sigma, history):                  # called by lm_climb after every accepted step
        write_json(path, dict(out, theta_current=as_dict(names, cur), sigma_current=as_dict(names, sigma),
                              history=history, running=True, seconds=time.time() - t0))

    theta, sigma, info, history = lm_climb(P, theta0, tag, on_iter=checkpoint)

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


def climb_arm(xp, use_gpu, point, arm):
    """All rungs of an arm from the seed, each later rung from the previous rung's fit."""
    rungs = C.ARMS[arm]
    dt = point_T_dt(C.signal_row(point))[1]
    theta, start = S.seed(point), "seed"
    for k, T in enumerate(rungs):
        Gd = build_grid(xp, use_gpu, T, dt)                   # response and inner product for observation time T
        stem = "lm" if k == len(rungs) - 1 else f"lm_T{T:g}"  # only the last rung is the arm's result lm_idx{p}.json
        out = run_rung(Gd, point, theta, arm, stem, start)
        del Gd
        if xp.__name__ == "cupy":                             # release the device memory of this T's grid
            xp.get_default_memory_pool().free_all_blocks()
        theta = np.array([out["theta_final"][n] for n in C.FIT_PARAMS])
        start = f"T{T:g}_final"
    return out


def climb(xp, use_gpu, point, arm):
    """--arm auto: "full", then "ladder" if "full" fails or ends below the 0PA overlap. --arm ladder: the ladder only."""
    if arm == "ladder":
        climb_arm(xp, use_gpu, point, "ladder")
        return
    floor = S.floor_overlap(point)                  # overlap of the 0PA best fit: a TK4 fit must beat it
    try:
        ov = climb_arm(xp, use_gpu, point, "full")["final_eval"]["overlap"]
    except Exception as exc:                        # noqa: BLE001  fall through to the ladder
        print(f"[FAIL full {C.point_label(point)}] {type(exc).__name__}: {exc}", flush=True)
        ov = -1.0
    print(f"[full {C.point_label(point)}] O={ov:.12f} vs 0PA floor {floor:.12f}: "
          f"{'worked' if ov >= floor else 'did not work, running the ladder'}", flush=True)
    if ov < floor:
        climb_arm(xp, use_gpu, point, "ladder")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", nargs="+", choices=C.POINTS, required=True)
    ap.add_argument("--arm", choices=("auto", "ladder"), default="auto",
                    help="auto: full, then the ladder if full ends below 0PA; ladder: the ladder only")
    args = ap.parse_args()
    check_branch()
    xp, use_gpu = C.ovl.load_backend()
    for point in args.points:
        try:
            climb(xp, use_gpu, point, args.arm)
        except Exception as exc:                            # noqa: BLE001  keep the batch going
            print(f"[FAIL {C.point_label(point)}] {type(exc).__name__}: {exc}", flush=True)
