"""Per-point fits of 0PA, 0PA + PN and 0PA + REL5_1, each at its own Fisher (SNR 20, T = config.T_FULL).

REL5_1 case from REL5_CASE (cases.py); a point without a Fisher in that case is left out (blank cell). For a prior
fit "fisher" is the data Fisher + the prior F; sigma_data is from the data Fisher alone (= sigma for free, 0PA, PN).

    load_points(case) -> one dict per grid point, sorted by idx:
        idx, a, e0
        fits[tag] for tag in TAGS: names, bias (best fit - injection, phases wrapped), sigma (marginal,
            every other fitted parameter marginalised), mismatch 1 - O, rho_crit {cl: value},
            max1d (max over INTRINSIC of |b|/sigma, its parameter)
Fishers: config.OLD_FISHERS/<reference tag> and results/fisher_at_best{_case} of the grid folder.
"""
import numpy as np

import config as C
from .. import make_summary as MS
from ..cases import CASE, fisher_path

CASE_LABEL = C.CASE_LABEL                                # legend / title text of each case
# Reference templates (make_summary.REFS = config.REFERENCES, default 0PA and 0PA + PN): BASE is the one r and the
# sigma ratios are measured against, OTHERS the further references shown beside the deviation fit.
REFS, BASE, BASE_LABEL = MS.REFS, MS.BASE, MS.BASE_LABEL
OTHERS = tuple(REFS)[1:]
SIGNAL = getattr(C, "SIGNAL_NAME", "1PA")              # the injected signal, in captions
TAGS = {**REFS, "rel5": CASE_LABEL[CASE]}
PHYS = list(C.PHYS)
# r = |b_ref| / |b| only over parameters the reference fit actually moved: a grid whose reference fits held some at
# the injection (bias exactly 0, r undefined) lists them in config.R_EXCLUDE
R_EXCLUDE = tuple(getattr(C, "R_EXCLUDE", ()))
R_PHYS = [n for n in PHYS if n not in R_EXCLUDE]
DEV = list(C.DEV_SLOTS)
A_VALUES = [-0.9, -0.5, 0.0, 0.5, 0.9]
E_VALUES = [0.1, 0.2, 0.3, 0.4, 0.5]


def fisher_json(tag, point, case=CASE):
    if tag == "rel5":
        return MS.new_fit(point, case)
    return MS.load(MS.OLD_FISHERS / tag / f"fisher_idx{point}.json")


def summarise(d):
    names, G = d["names"], np.asarray(d["fisher"])
    sd = np.sqrt(np.abs(np.diag(MS.covariance(G))))
    sd_data = np.sqrt(np.abs(np.diag(MS.covariance(np.asarray(d.get("fisher_data", d["fisher"]))))))
    D = MS.nd_distance(G, names, d["bias"])
    return dict(names=names, bias=dict(zip(names, d["bias"])), sigma=dict(zip(names, sd)),
                sigma_data=dict(zip(names, sd_data)),
                mismatch=1 - d["final_eval"]["overlap"], D=D,
                rho_crit={cl: MS.rho_crit(D, cl) for cl in MS.CLS},
                max1d=MS.max_1d(G, names, d["bias"]))


def point_record(point, case=CASE):
    row = C.signal_row(point)
    return dict(idx=int(point), a=round(float(row[C.COL["a"]]), 2), e0=round(float(row[C.COL["e0"]]), 2),
                fits={tag: summarise(fisher_json(tag, point, case)) for tag in TAGS})


def load_points(case=CASE):
    return [point_record(p, case) for p in C.POINTS if fisher_path(p, case).exists()]


def grid(points, value):
    """5 x 5 array of value(point): rows e0 = 0.1 .. 0.5, columns a = -0.9 .. 0.9."""
    g = np.full((len(E_VALUES), len(A_VALUES)), np.nan)
    for p in points:
        g[E_VALUES.index(p["e0"]), A_VALUES.index(p["a"])] = value(p)
    return g
