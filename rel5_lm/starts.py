"""Where an LM climb starts, what its prior is centred on, and the overlap it must beat. Everything is read from disk.

All vectors are in config.FIT_PARAMS order (the physical parameters config.PHYS, then config.DEV_SLOTS).

    seed(point)              the injected physical parameters + the phase-fitted coefficients
                             (results/seeds.json, written by make_seeds.py)
    cpu_start(point)         the CPU free phase fit (EMRI_v_3/phase_fit_v3.py): its m1, m2, a, p0, e0, phases and
                             coefficients; qS, phiS at the injection (the CPU fit has no sky angles)
    cpu_coeffs(point, blk)   the CPU fit's coefficients; blk "free" or "at_injection" (a prior centre)
    free_fit(point)          the finished free LM fit: the higher-overlap one of the "full" and "ladder" arms
    floor_theta(point)       the best fit behind the floor, coefficients 0 (start of a "from_<floor>" arm)
    floor_overlap(point)     the 0PA best-fit overlap (config.OLD_BEST_FITS): a deviation fit below it has failed
"""
import json

import numpy as np

import config as C


def lm_file(arm, point):
    """The result file of an arm at a point."""
    return C.OUT_ROOT / arm / f"lm_{C.point_label(point)}.json"


def vector(d):
    """{name: value} -> array in config.FIT_PARAMS order."""
    return np.array([d[n] for n in C.FIT_PARAMS])


# ------------------------------------------------------------------------------------------------------------
# Starting points
# ------------------------------------------------------------------------------------------------------------
def seed(point):
    return vector(json.loads(C.SEEDS_FILE.read_text())[point])


def cpu_fit(point):
    """The CPU phase-fit record of a point (config.CPU_FIT, with {point} filled in)."""
    return json.loads(C.CPU_FIT.with_name(C.CPU_FIT.name.format(point=point)).read_text())


def cpu_start(point):
    free = cpu_fit(point)["free"]
    row = C.signal_row(point)
    theta = {n: C.injected_value(row, n) for n in C.FIT_PARAMS}                       # everything at the injection,
    theta.update({n: float(free["theta"][n]) for n in C.PHYS if n in free["theta"]})  # then what the CPU fit moved,
    theta.update(zip(C.DEV_SLOTS, map(float, free["coeffs"])))                         # and its coefficients
    return vector(theta)


def cpu_coeffs(point, block):
    return np.array(cpu_fit(point)[block]["coeffs"], dtype=float)


def free_fit(point):
    """The finished free LM fit (the higher overlap of "full" and "ladder"), or None if neither has finished."""
    fits = [json.loads(f.read_text()) for f in (lm_file(a, point) for a in ("full", "ladder")) if f.exists()]
    fits = [f for f in fits if not f.get("running")]
    return max(fits, key=lambda f: f["final_eval"]["overlap"]) if fits else None


def free_fit_theta(point):
    fit = free_fit(point)
    if fit is None:
        raise SystemExit(f"no finished free fit at {C.point_label(point)}")
    return vector(fit["theta_final"])


def prior_start(point, how):
    """The start of a prior arm, config.PRIOR_START: "cpu_free" (the CPU free fit) or "full" (the free LM fit)."""
    return cpu_start(point) if how == "cpu_free" else free_fit_theta(point)


def coeffs_from(point):
    """The deviation coefficients of another point's finished "full" climb (for the reseed arm)."""
    r = json.loads(lm_file("full", point).read_text())
    if r.get("running"):
        raise SystemExit(f"full climb of {C.point_label(point)} is not finished")
    return np.array([r["theta_final"][n] for n in C.DEV_SLOTS])


# ------------------------------------------------------------------------------------------------------------
# What a fit must beat
# ------------------------------------------------------------------------------------------------------------
def floor_theta(point):
    """The best fit the floor comes from (config.OLD_BEST_FITS[ACCEPT_FLOOR], coefficients 0), in FIT_PARAMS order:
    the start of the "from_<floor>" arm, e.g. from_1pa, which can only end at or above the floor."""
    rec = json.loads(C.OLD_BEST_FITS.read_text())[C.ACCEPT_FLOOR][point]["theta_final"]
    return vector({n: rec.get(n, C.DEV_INJ.get(n, 0.0)) for n in C.FIT_PARAMS})


def floor_overlap(point):
    return json.loads(C.OLD_BEST_FITS.read_text())[C.ACCEPT_FLOOR][point]["final_eval"]["overlap"]
