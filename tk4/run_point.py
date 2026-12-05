"""The whole fit of one grid point: CPU seed, then the GPU Levenberg-Marquardt climb of the 0PA + TK4 template.

    1. seed   results/seeds/seed_{label}.json: the injection plus CPU phase-fitted TK4 coefficients (seeds.py).
              Made here if it is not on disk yet; --seed-only stops after this step (no GPU needed).
    2. full   LM climb at T = config.T_FULL from the seed.
    3. ladder the T ladder config.LADDER, each rung starting from the previous rung's fit. Runs only if "full" fails
              or ends below the 0PA best-fit overlap (TK4 contains 0PA at zero coefficients, so ending below it
              means the climb got stuck), or straight away with --arm ladder.

Output
    each rung   -> results/{arm}/lm_T{T}_{label}.json      label = idx4
    last rung   -> results/{arm}/lm_{label}.json           (the arm's result)
Each JSON is rewritten after every accepted step (running = true), so a walltime kill leaves the latest point.

Run (from the grid folder):
    python run_point.py --points 4                 # seed (if needed) + LM, GPU
    python run_point.py --points 4 --seed-only     # just the CPU seed
"""
import argparse
import json
import time

import numpy as np

import config as C
from .env import check_branch, write_json
from .lm import lm_climb
from .model import build_grid, build_point, evaluate, point_dt
from .seeds import seed_file, seed_point


# ------------------------------------------------------------------------------------------------------------
# Results on disk
# ------------------------------------------------------------------------------------------------------------
def lm_file(arm, point):
    """The result file of an arm at a point."""
    return C.OUT_ROOT / arm / f"lm_{C.point_label(point)}.json"


def best_fit(point):
    """(arm, fit JSON) of the higher-overlap arm at a point; a fit still running counts at its latest step."""
    fits = [(arm, json.loads(path.read_text())) for arm in C.ARMS if (path := lm_file(arm, point)).exists()]
    return max(fits, key=lambda af: (af[1].get("final_eval") or af[1]["history"][-1])["overlap"])


def floor_overlap(point):
    """The overlap of the 0PA best fit (config.BASELINE_FITS): a TK4 fit below it has failed."""
    return json.loads(C.BASELINE_FITS.read_text())[point]["final_eval"]["overlap"]


def seed(point):
    """The LM start in config.FIT_PARAMS order, computing the CPU seed first if it is not on disk."""
    path = seed_file(point)
    if not path.exists():
        write_json(path, seed_point(point))
    d = json.loads(path.read_text())
    return np.array([d[n] for n in C.FIT_PARAMS])


# ------------------------------------------------------------------------------------------------------------
# LM climbs
# ------------------------------------------------------------------------------------------------------------
def as_dict(vec):
    return dict(zip(C.FIT_PARAMS, map(float, vec)))


def run_rung(Gd, point, theta0, arm, stem, start):
    """LM climb from theta0 at the observation time of Gd -> results/{arm}/{stem}_{label}.json.
    start says where theta0 came from (stored in the JSON)."""
    label, sig_row = C.point_label(point), C.signal_row(point)
    P = build_point(Gd, sig_row, C.FIT_PARAMS)            # signal, template, inner product, derivatives at this T
    tag = f"{arm} {stem} T={Gd['T']} {start} {label}"
    path = C.OUT_ROOT / arm / f"{stem}_{label}.json"
    t0 = time.time()

    first = evaluate(P, theta0)
    print(f"[START {tag}] O={first['overlap']:.12f} chi2={first['chi2']:.6e} rho_s={first['rho_s']:.6f}", flush=True)
    out = dict(grid=C.GRID, signal="1PA", template="0PA + TK4", arm=arm, stem=stem, start=start, point=point,
               a_inj=float(sig_row[C.COL["a"]]), e0_inj=float(sig_row[C.COL["e0"]]), params=C.FIT_PARAMS,
               chi2_spin=float(sig_row[C.COL["chi2"]]), gen=str(C.GEN), drop_dc=C.DROP_DC,
               tdi="2nd generation, AE", setup=C.SETUP, dt=Gd["dt"], T=Gd["T"],
               theta_inj={n: C.injected_value(sig_row, n) for n in C.FIT_PARAMS},
               theta_start=as_dict(theta0), start_eval=first)

    def checkpoint(cur, sigma, history):                  # lm_climb calls this after every accepted step
        write_json(path, dict(out, theta_current=as_dict(cur), sigma_current=as_dict(sigma),
                              history=history, running=True, seconds=time.time() - t0))

    theta, sigma, info, history = lm_climb(P, theta0, tag, on_iter=checkpoint)

    final = evaluate(P, theta)
    out.update(theta_final=as_dict(theta), final_eval=final, sigma_final=as_dict(sigma), info=info,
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
    dt = point_dt(C.signal_row(point))
    theta, start = seed(point), "seed"
    for k, T in enumerate(rungs):
        Gd = build_grid(xp, use_gpu, T, dt)                   # response, inner product and SEF for this T
        stem = "lm" if k == len(rungs) - 1 else f"lm_T{T:g}"  # only the last rung is the arm's result lm_idx{p}.json
        out = run_rung(Gd, point, theta, arm, stem, start)
        del Gd
        if xp.__name__ == "cupy":                             # free this T's device memory before the next rung
            xp.get_default_memory_pool().free_all_blocks()
        theta = np.array([out["theta_final"][n] for n in C.FIT_PARAMS])
        start = f"T{T:g}_final"
    return out


def climb(xp, use_gpu, point, arm):
    """--arm auto: "full", then "ladder" if "full" fails or ends below the 0PA overlap. --arm ladder: the ladder only."""
    if arm == "ladder":
        climb_arm(xp, use_gpu, point, "ladder")
        return
    floor = floor_overlap(point)
    try:
        ov = climb_arm(xp, use_gpu, point, "full")["final_eval"]["overlap"]
    except Exception as exc:                        # noqa: BLE001  fall through to the ladder
        print(f"[FAIL full {C.point_label(point)}] {type(exc).__name__}: {exc}", flush=True)
        ov = -1.0
    worked = ov >= floor
    print(f"[full {C.point_label(point)}] O={ov:.12f} vs 0PA floor {floor:.12f}: "
          f"{'worked' if worked else 'did not work, running the ladder'}", flush=True)
    if not worked:
        climb_arm(xp, use_gpu, point, "ladder")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", nargs="+", choices=C.POINTS, required=True)
    ap.add_argument("--arm", choices=("auto", "ladder"), default="auto",
                    help="auto: full, then the ladder if full ends below 0PA; ladder: the ladder only")
    ap.add_argument("--seed-only", action="store_true", help="make the CPU seeds and stop (no GPU)")
    args = ap.parse_args()
    check_branch()
    if args.seed_only:
        for point in args.points:
            seed(point)
        return
    xp, use_gpu = C.ovl.load_backend()
    for point in args.points:
        try:
            climb(xp, use_gpu, point, args.arm)
        except Exception as exc:                            # noqa: BLE001  keep the batch going
            print(f"[FAIL {C.point_label(point)}] {type(exc).__name__}: {exc}", flush=True)
