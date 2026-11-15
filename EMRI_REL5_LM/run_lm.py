"""GPU LM climbs of the 0PA + REL5_1 template on the EMRI grid (14 parameters: 9 physical + 5 coefficients).

    full   : one LM climb at T = config.T_FULL from the seed (results/seeds.json, make_seeds.py)
    ladder : the T ladder config.LADDER, run only when "full" ends below the 0PA best-fit overlap
    reseed : (--coeff-seed-from J) one climb at T_FULL, physical parameters at the injection, deviation
             coefficients from point J's "full" final fit; used to look for another maximum at a point
    prior_1 : (--arm prior_1) from the CPU free phase fit, with the Gaussian prior on the coefficients
             (config.py, "prior arm"); "prior_1_ladder" if that ends below the 0PA floor
    prior_2    : (--arm prior_2) from the free LM fit, all5 prior k = 0.3 centred on the CPU at-injection
             coefficients (config.PRIOR_CENTRE); "prior_2_ladder" if that ends below the 0PA floor

    rung at T  -> results/{arm}/lm_T{T}_{label}.json
    last rung  -> results/{arm}/lm_{label}.json       label = idx4
Each JSON is rewritten after every accepted step, so a walltime kill still leaves the latest point.
Run (GPU):  python run_lm.py --points 4
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np

import config as C
from lm import fisher_and_gradient, lm_climb
from model import build_grid, build_point, evaluate, point_T_dt


# --- output ----------------------------------------------------------------
def save(out):
    d = C.OUT_ROOT / out["arm"]
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{out['stem']}_{C.point_label(out['point'])}.json"
    with open(f"{path}.tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(f"{path}.tmp", path)


def as_dict(names, vec):
    return dict(zip(names, map(float, vec)))


def check_branch():
    """Stop if SuperKludge_r is not on the branch that carries REL5_1."""
    branch = subprocess.run(["git", "-C", str(C.SUPERKLUDGE), "branch", "--show-current"],
                            capture_output=True, text=True).stdout.strip()
    print(f"SuperKludge_r branch: {branch}", flush=True)
    if branch != C.SUPERKLUDGE_BRANCH:
        raise SystemExit(f"SuperKludge_r is on {branch!r}, need {C.SUPERKLUDGE_BRANCH!r}")


# --- seeds and floor ---------------------------------------------------------
def seed(point):
    """Injected physical parameters + phase-fitted REL5_1 coefficients (make_seeds.py)."""
    s = json.loads(C.SEEDS_FILE.read_text())[point]
    return np.array([s[n] for n in C.FIT_PARAMS])


def floor_overlap(point):
    """Overlap a working climb must reach: the 0PA best fit of EMRI_1PA_PN_DEV (same TDI setup)."""
    return json.loads(C.OLD_BEST_FITS.read_text())[C.ACCEPT_FLOOR][point]["final_eval"]["overlap"]


def coeffs_from(point):
    """Deviation coefficients of another point's finished "full" climb."""
    r = json.loads((C.OUT_ROOT / "full" / f"lm_{C.point_label(point)}.json").read_text())
    if r.get("running"):
        raise SystemExit(f"full climb of {C.point_label(point)} is not finished")
    return np.array([r["theta_final"][n] for n in C.DEV_SLOTS])


# --- prior arm ----------------------------------------------------------------
def cpu_start(point):
    """The CPU free phase fit (REL5_1): its m1, m2, a, p0, e0, phases and coefficients; qS, phiS injected."""
    free = json.loads(C.CPU_FIT.with_name(C.CPU_FIT.name.format(point=point)).read_text())["free"]
    row = C.signal_row(point)
    theta = {n: C.injected_value(row, n) for n in C.FIT_PARAMS}
    theta.update({n: float(free["theta"][n]) for n in C.PHYS if n in free["theta"]})
    theta.update(zip(C.DEV_SLOTS, map(float, free["coeffs"])))
    return np.array([theta[n] for n in C.FIT_PARAMS])


def cpu_coeffs(point, block):
    """REL5_1 coefficients of the CPU phase fit: block "free" or "at_injection"."""
    fit = json.loads(C.CPU_FIT.with_name(C.CPU_FIT.name.format(point=point)).read_text())
    return np.array(fit[block]["coeffs"], dtype=float)


def full_lm_start(point):
    """The free LM best fit ("full" arm)."""
    r = json.loads((C.OUT_ROOT / "full" / f"lm_{C.point_label(point)}.json").read_text())
    if r.get("running"):
        raise SystemExit(f"full climb of {C.point_label(point)} is not finished")
    return np.array([r["theta_final"][n] for n in C.FIT_PARAMS])


def prior_start(point, how):
    return cpu_start(point) if how == "cpu_free" else full_lm_start(point)


def covariance(G):
    """G^-1, inverted in Jacobi-rescaled coordinates."""
    d = np.sqrt(np.abs(np.diag(G)))
    return np.linalg.inv(G / np.outer(d, d)) / np.outer(d, d)


def prior_directions(S, names, u, D):
    """Coefficient-space directions a prior can constrain (config.PRIOR_DIRS), as raw-coefficient vectors v; the
    constrained quantity is v^T (c - mu)."""
    ic = [names.index(n) for n in C.DEV_SLOTS]
    S_cc = S[np.ix_(ic, ic)]
    return {"u1": u / D, "w_m2": np.linalg.solve(S_cc, S[ic, names.index("m2")])}


def rank1_term(v, S_cc, width):
    """v v^T / (k^2 v^T Sigma_cc v): a Gaussian on v^T (c - mu) of width k times its data sigma."""
    return np.outer(v, v) / (width ** 2 * float(v @ S_cc @ v))


def build_prior(P, theta, width=1.0, dirs=("u1",), mu_c=None):
    """Gaussian prior on the deviation coefficients at theta (config.py, prior arm): per direction in dirs one rank-1
    term of width k data sigmas, or for "all5" Sigma_cc^-1 / k^2 (width k in every direction); F scales as 1/k^2.
    Centred on theta, with its coefficients replaced by mu_c if given (F acts on the coefficients only)."""
    dH, _ = P["derivs"](theta, None)
    G, _ = fisher_and_gradient(P, dH, P["residual"](P["make_h"](theta)))
    ic = [P["names"].index(n) for n in C.DEV_SLOTS]
    S = covariance(G)
    S_cc = S[np.ix_(ic, ic)]
    D = np.sqrt(np.diag(S_cc))
    R = S_cc / np.outer(D, D)
    evals, evecs = np.linalg.eigh(R)
    lam, u = float(evals[-1]), evecs[:, -1]
    V = prior_directions(S, P["names"], u, D)
    F = np.zeros_like(G)
    for d in dirs:
        F[np.ix_(ic, ic)] += np.linalg.inv(S_cc) / width ** 2 if d == "all5" else rank1_term(V[d], S_cc, width)
    print(f"[prior] width k = {width:g} data sigma along {', '.join(dirs)}; correlation eigenvalues "
          f"{np.array2string(evals, precision=3)}; u = "
          + ", ".join(f"{n} {x:+.3f}" for n, x in zip(C.DEV_SLOTS, u))
          + "; sigma_c = " + ", ".join(f"{n} {x:.3g}" for n, x in zip(C.DEV_SLOTS, D)), flush=True)
    mu = np.array(theta, dtype=float)
    if mu_c is not None:
        mu[ic] = mu_c
    print("[prior] centre " + ", ".join(f"{n} {x:+.4g}" for n, x in zip(C.DEV_SLOTS, mu[ic])), flush=True)
    drift = drift_along_u(P, mu, u, lam, D)
    return dict(F=F, mu=mu, u=u, lam_max=lam, width=width, dirs=list(dirs),
                directions={d: V[d].tolist() for d in dirs if d in V}, corr_evals=evals, sigma_c=D, G_start=G,
                drift_check=drift)


def drift_along_u(P, theta, u, lam, D):
    """How far the earlier unconstrained climb ("full", or "ladder" if that is better) ends from the prior centre
    theta (its coefficients), in correlation units: the fraction of |D^-1 dc|^2 along u and the move along u in data sigmas."""
    point = P["point"]
    fits = [json.loads(f.read_text()) for f in (C.OUT_ROOT / a / f"lm_{C.point_label(point)}.json"
                                                 for a in ("full", "ladder")) if f.exists()]
    fits = [f for f in fits if not f.get("running")]
    if not fits:
        return None
    best = max(fits, key=lambda f: f["final_eval"]["overlap"])
    ic = [P["names"].index(n) for n in C.DEV_SLOTS]
    dc = (np.array([best["theta_final"][n] for n in C.DEV_SLOTS]) - np.asarray(theta)[ic]) / D
    along = float(dc @ u)
    out = dict(arm=best["arm"], frac_along_u=along ** 2 / float(dc @ dc), sigmas_along_u=along / np.sqrt(lam),
               norm_corr_units=float(np.linalg.norm(dc)))
    print(f"[prior] earlier {best['arm']} fit moved the coefficients {out['sigmas_along_u']:+.2f} sigma along u; "
          f"{100 * out['frac_along_u']:.1f}% of the move (correlation units) lies along u", flush=True)
    return out


def prior_record(prior):
    return {k: np.asarray(v).tolist() if isinstance(v, np.ndarray) else v for k, v in prior.items()}


def prior_from_record(rec):
    return dict(F=np.array(rec["F"]), mu=np.array(rec["mu"]))


# --- one rung --------------------------------------------------------------
# --- one rung --------------------------------------------------------------
def run_rung(Gd, point, theta0, arm, stem, start, prior=None):
    """LM climb at one point and one observation time, from theta0. prior: None, "build" (build_prior at theta0)
    or a prior dict; it is written to the output as "prior"."""
    names = C.FIT_PARAMS
    sig_row = C.signal_row(point)
    P = build_point(Gd, sig_row, names)
    tag = f"{arm} {stem} T={Gd['T']} {start} {C.point_label(point)}"
    t0 = time.time()
    if isinstance(prior, str):
        base = arm.removesuffix("_ladder")
        prior = build_prior(dict(P, point=point), theta0, C.PRIOR_WIDTH[base], C.PRIOR_DIRS[base],
                            cpu_coeffs(point, C.PRIOR_CENTRE[base]))

    first = evaluate(P, theta0)
    print(f"[START {tag}] O={first['overlap']:.12f} chi2={first['chi2']:.6e} "
          f"rho_s={first['rho_s']:.6f}", flush=True)
    out = dict(grid=C.GRID, signal="1PA", template=C.TEMPLATE, arm=arm, stem=stem, start=start,
               point=point, a_inj=float(sig_row[C.COL["a"]]), e0_inj=float(sig_row[C.COL["e0"]]),
               params=names, chi2_spin=float(sig_row[C.COL["chi2"]]), gen=str(C.GEN),
               drop_dc=C.DROP_DC, tdi="2nd generation, AE", setup=C.SETUP, dt=Gd["dt"], T=Gd["T"],
               theta_inj={n: C.injected_value(sig_row, n) for n in names},
               theta_start=as_dict(names, theta0), start_eval=first)
    if prior is not None:
        out["prior"] = prior_record(prior)

    def checkpoint(cur, sigma, history):
        save(dict(out, theta_current=as_dict(names, cur), sigma_current=as_dict(names, sigma),
                  history=history, running=True, seconds=time.time() - t0))

    theta, sigma, info, history = lm_climb(P, theta0, tag, on_iter=checkpoint, prior=prior)
    final = evaluate(P, theta)
    out.update(theta_final=as_dict(names, theta), final_eval=final,
               sigma_final=as_dict(names, sigma), info=info, history=history, running=False,
               seconds=time.time() - t0)
    save(out)
    print(f"[DONE {tag}] O {first['overlap']:.12f} -> {final['overlap']:.12f}  "
          f"chi2 {first['chi2']:.6e} -> {final['chi2']:.6e}  iters={info['n_iter']} "
          f"accepted={info['n_accept']} stop={info['stop_reason']}  {out['seconds']:.1f} s",
          flush=True)
    print("theta_final = " + ", ".join(f"{n}={v!r}" for n, v in out["theta_final"].items()), flush=True)
    print("bias        = " + ", ".join(f"{n}={out['theta_final'][n] - out['theta_inj'][n]:+.6g}" for n in C.PHYS),
          flush=True)
    return out


# --- arms ------------------------------------------------------------------
def free_gpu(xp):
    """Release the cached device memory of a grid that is no longer needed."""
    if xp.__name__ == "cupy":
        xp.get_default_memory_pool().free_all_blocks()


def climb_arm(xp, use_gpu, point, arm, theta=None, start="seed", prior=None):
    """The rungs of an arm. prior="build" builds the prior at the first rung and keeps it for the others."""
    rungs = C.ARMS[arm]
    dt = point_T_dt(C.signal_row(point))[1]
    theta = seed(point) if theta is None else theta
    for k, t in enumerate(rungs):
        Gd = build_grid(xp, use_gpu, t, dt)
        stem = "lm" if k == len(rungs) - 1 else f"lm_T{t:g}"
        out = run_rung(Gd, point, theta, arm, stem, start, prior)
        if prior is not None:
            prior = prior_from_record(out["prior"])
        del Gd
        free_gpu(xp)
        theta = np.array([out["theta_final"][n] for n in C.FIT_PARAMS])
        start = f"T{t:g}_final"
    return out


def climb_point(xp, use_gpu, point):
    """The full-T arm; then the ladder if that failed or ended below the 0PA floor."""
    floor = floor_overlap(point)
    try:
        ov = climb_arm(xp, use_gpu, point, "full")["final_eval"]["overlap"]
    except Exception as exc:                                # noqa: BLE001  fall through to the ladder
        print(f"[FAIL full {C.point_label(point)}] {type(exc).__name__}: {exc}", flush=True)
        ov = -1.0
    verdict = "worked" if ov >= floor else "did not work"
    print(f"[full {C.point_label(point)}] O={ov:.12f} vs 0PA floor {floor:.12f}: {verdict}", flush=True)
    if ov < floor:
        climb_arm(xp, use_gpu, point, "ladder")


def reseed(xp, use_gpu, points, src):
    """Reseed arm: injected physical parameters + the deviation coefficients of point src."""
    c = coeffs_from(src)
    for point in points:
        theta = seed(point)
        theta[len(C.PHYS):] = c
        print(f"[reseed {C.point_label(point)}] coefficients from {C.point_label(src)}: "
              + ", ".join(f"{n}={v:.6g}" for n, v in zip(C.DEV_SLOTS, c)), flush=True)
        out = climb_arm(xp, use_gpu, point, "reseed", theta, f"coeffs_{C.point_label(src)}")
        old = json.loads((C.OUT_ROOT / "full" / f"lm_{C.point_label(point)}.json").read_text())
        print(f"[reseed {C.point_label(point)}] O={out['final_eval']['overlap']:.12f} vs full "
              f"{old['final_eval']['overlap']:.12f}; m1 bias {out['theta_final']['m1'] - out['theta_inj']['m1']:+.4f} "
              f"vs full {old['theta_final']['m1'] - old['theta_inj']['m1']:+.4f}", flush=True)


def prior_point(xp, use_gpu, point, arm="prior_1"):
    """A prior arm (config.PRIOR_WIDTH, PRIOR_DIRS, PRIOR_CENTRE) from config.PRIOR_START; then its ladder if that
    ended below the 0PA floor."""
    floor = floor_overlap(point)
    start = C.PRIOR_START[arm]
    theta = prior_start(point, start)
    try:
        ov = climb_arm(xp, use_gpu, point, arm, theta, start, "build")["final_eval"]["overlap"]
    except Exception as exc:                                # noqa: BLE001  fall through to the ladder
        print(f"[FAIL {arm} {C.point_label(point)}] {type(exc).__name__}: {exc}", flush=True)
        ov = -1.0
    verdict = "worked" if ov >= floor else "did not work"
    print(f"[{arm} {C.point_label(point)}] O={ov:.12f} vs 0PA floor {floor:.12f}: {verdict}", flush=True)
    if ov < floor:
        climb_arm(xp, use_gpu, point, f"{arm}_ladder", theta, start, "build")


def reseed(xp, use_gpu, points, src):
    """Reseed arm: injected physical parameters + the deviation coefficients of point src."""
    c = coeffs_from(src)
    for point in points:
        theta = seed(point)
        theta[len(C.PHYS):] = c
        print(f"[reseed {C.point_label(point)}] coefficients from {C.point_label(src)}: "
              + ", ".join(f"{n}={v:.6g}" for n, v in zip(C.DEV_SLOTS, c)), flush=True)
        out = climb_arm(xp, use_gpu, point, "reseed", theta, f"coeffs_{C.point_label(src)}")
        old = json.loads((C.OUT_ROOT / "full" / f"lm_{C.point_label(point)}.json").read_text())
        print(f"[reseed {C.point_label(point)}] O={out['final_eval']['overlap']:.12f} vs full "
              f"{old['final_eval']['overlap']:.12f}; m1 bias {out['theta_final']['m1'] - out['theta_inj']['m1']:+.4f} "
              f"vs full {old['theta_final']['m1'] - old['theta_inj']['m1']:+.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", nargs="+", choices=C.POINTS, required=True)
    ap.add_argument("--coeff-seed-from", choices=C.POINTS, default=None,
                    help="reseed arm only: take the deviation coefficients from this point's full fit")
    ap.add_argument("--arm", choices=("auto", "prior_1", "prior_2"), default="auto",
                    help="auto: full, then the ladder if full ends below 0PA; prior_1: the prior arm "
                         "(config.py, config.PRIOR_POINTS)")
    args = ap.parse_args()

    check_branch()
    xp, use_gpu = C.ovl.load_backend()
    if args.coeff_seed_from is not None:
        reseed(xp, use_gpu, args.points, args.coeff_seed_from)
        return
    for point in args.points:
        try:
            if args.arm == "auto":
                climb_point(xp, use_gpu, point)
            else:
                prior_point(xp, use_gpu, point, args.arm)
        except Exception as exc:                            # noqa: BLE001  keep the batch going
            print(f"[FAIL {C.point_label(point)}] {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
