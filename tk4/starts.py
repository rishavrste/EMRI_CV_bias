"""Where an LM climb starts and the overlap it must beat. Everything is read from disk.

All vectors are in config.FIT_PARAMS order (the physical parameters config.PHYS, then config.DEV_SLOTS).

    seed(point)            the injected physical parameters + the phase-fitted TK4 coefficients
                           (results/seeds/seed_{label}.json, written by seeds.py)
    free_fit(point)        the finished LM fit: the higher-overlap one of the "full" and "ladder" arms
    floor_overlap(point)   the 0PA best-fit overlap (config.BASELINE_FITS): a TK4 fit below it has failed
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


def seed(point):
    return vector(json.loads((C.OUT_ROOT / "seeds" / f"seed_{C.point_label(point)}.json").read_text()))


def free_fit(point):
    """The finished LM fit (the higher overlap of "full" and "ladder"), or None if neither has finished."""
    fits = [json.loads(f.read_text()) for f in (lm_file(a, point) for a in C.ARMS) if f.exists()]
    fits = [f for f in fits if not f.get("running")]
    return max(fits, key=lambda f: f["final_eval"]["overlap"]) if fits else None


def floor_overlap(point):
    return json.loads(C.BASELINE_FITS.read_text())[point]["final_eval"]["overlap"]
