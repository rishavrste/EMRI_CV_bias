"""Controls and paths: 2PA signal vs 1PA + the 1PA-relative rel_4 deviation, IMRI grid, 2nd-generation TDI, A and E.

Signal  : 2PA, (evolve_1PA, evolve_primary, evolve_2PA) = (True, False, True), no deviation.
Template: 1PA, (True, False, False), plus the four coefficients and the secondary spin chi2 free.

Deviation (SuperKludge_r @ 1PA_rel_4, few/trajectory/ode/flux.py), X = pdot, edot, Omega_phi, Omega_r:
    X += eta * X_1PA(p, e) * c_X * v,      v = p^-1/2,  eta = m1 m2 / (m1 + m2)^2,  X_1PA = eta * pdot1PA(a, p, e, chi2) ...
i.e. rel_4 one order down. additional_args = [chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included,
c_p, c_e, c_Omphi, c_Omr].

The GPU waveform LM of the shared code ../rel5_lm (copied onto this branch from EMRI_1PA_DEV, model.py extended so the
template's chi2 can be fitted). Settings as IMRI_rel_4/config.py except: flags, branch, chi2 free, the start (the
injection with c = 0, user 2026-11-30) and the overlap floor (the SK_files 1PA-vs-2PA LM fits, re-scored here).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SK_FILES = Path("/scratch/e1583490/SK_files")      # holds overlap.py and data/
OUT_ROOT = HERE / "results"
SEEDS_FILE = OUT_ROOT / "seeds.json"               # make_seeds.py: the injection, c = 0
# The 1PA reference: SK_files LM 1PA-vs-2PA best fits (chi2 free), re-scored in this stack by make_baseline.py
SK_1PA_FIT = SK_FILES / "data" / "recovered" / "lm" / "recovered_parameter_array_IMRI_1pa.npy"
SK_1PA_OVERLAP = SK_FILES / "data" / "recovered" / "lm" / "recovered_parameter_array_IMRI_1pa_overlap.npy"
OLD_BEST_FITS = OUT_ROOT / "baseline_1pa.json"     # make_baseline.py -> {"1pa": {point: {..., final_eval}}}
OLD_FISHERS = OUT_ROOT / "baseline_fisher"          # make_baseline_fisher.py -> 1pa/fisher_idx{p}.json
# Reference templates of make_summary.py and the plots, {tag: label}: Fishers in OLD_FISHERS/<tag>/. The first is the
# one r and the sigma ratios are measured against. Only 1PA here: no 1PA + PN fit of the 2PA signal exists.
REFERENCES = {"1pa": "1PA"}
# the SK_files 1PA fits held qS, phiS at the injection (bias exactly 0), so r = |b_1PA| / |b| is undefined for them:
# r, r tables and counts run over the other 8 (plots/data.py R_PHYS). Sigma, critical SNR and overall r keep all 10.
R_EXCLUDE = ("qS", "phiS")
REF_NOTE = ("1PA = the SK_files LM 1PA-vs-2PA best fits (chi2 free), re-scored here; at 14 points the 1PA + "
            "1PA_REL4 fit is that same fit with c = 0 (from_1pa arm).")
SUPERKLUDGE = Path("/home/svu/e1583490/packages_to_install/SuperKludge_r")
SUPERKLUDGE_BRANCH = "1PA_rel_4"

sys.path.insert(0, str(SK_FILES))
import overlap as ovl                                          # noqa: E402  (SK_files/overlap.py)

# --- case ------------------------------------------------------------------
GRID = "IMRI"
TEMPLATE = "1pa_rel4"
SIGNAL_NAME = "2PA"                      # run_lm.py writes it into each result
POINTS = tuple(str(i) for i in range(25))

SIGNAL_FLAGS = (True, False, True)       # 2PA injection
TEMPLATE_FLAGS = (True, False, False)    # 1PA

# Deviation coefficients in additional_args order (slots 5-8). The signal has none.
DEV_SLOTS = ["c_p", "c_e", "c_Omphi", "c_Omr"]
DEV_INJ = {n: 0.0 for n in DEV_SLOTS}
FORM_NAME = "1PA_REL4"                   # in plot titles and the summary
FORM_EQ = "X += η X_1PA c_X v,  v = p^-1/2"

# Sky position and chi2 free (chi2: user, 2026-11-30); distance, spin orientation, Phi_theta0 at the injected values.
PHYS = ["m1", "m2", "a", "p0", "e0", "qS", "phiS", "Phi_phi0", "Phi_r0", "chi2"]
FIT_PARAMS = PHYS + DEV_SLOTS

# --- arms ------------------------------------------------------------------
# Start: the injection with c = 0 (user, 2026-11-30), i.e. plain 1PA at the injection. "full" climbs at T_FULL;
# "ladder" runs only when "full" ends below the 1PA floor: 1PA is nested at c = 0, so a fit below it has failed.
T_FULL = 1.0
LADDER = (0.95, 0.975, 0.99, 1.0)        # as IMRI_rel_4
# "from_1pa" (user, 2026-11-30): where full and ladder end below the floor, one climb at T_FULL from the SK_files 1PA
# best fit (baseline_1pa.json) with c = 0 -> results/from_1pa/.
# "from_cpu" (user, 2026-12-01): where from_1pa only reproduced 1PA (c stays at 0 on the flat ridge), one climb at
# T_FULL from the CPU free phase fit (phase_fit.py, job 742217: its m1, m2, a, p0, e0, phases, chi2 and c; qS, phiS at
# the injection) -> results/from_cpu/, with the tighter target ARM_OVERLAP_TARGET so it can pass a 1e-11 floor.
ARMS = {"full": (T_FULL,), "ladder": LADDER, "from_1pa": (T_FULL,), "from_cpu": (T_FULL,)}
CPU_FIT = OUT_ROOT / "phase_fit_IMRI_idx{point}.json"       # starts.cpu_fit fills in {point}
ARM_OVERLAP_TARGET = {"from_cpu": 1 - 1e-13}                 # user, 2026-12-01; other arms keep OVERLAP_TARGET
ACCEPT_FLOOR = "1pa"

# No prior arm here; the shared code reads these names.
PRIOR_WIDTH, PRIOR_DIRS, PRIOR_CENTRE, PRIOR_START, PRIOR_TEXT = {}, {}, {}, {}, {}

# --- Fisher / summary / plot cases -----------------------------------------------
CASES = {"free": ("full", "ladder", "from_1pa", "from_cpu")}

# --- plots (rel5_lm/plots) ------------------------------------------------------------
PLOT_TITLE = "IMRI: 2PA signal, 1PA templates (T = 1 yr, 2nd-generation TDI AE, SNR 20)"
CASE_LABEL = {"free": "1PA + 1PA_REL4"}
CASE_TITLE = {"free": "free (all 25 free fits)"}
COMPARE_CASES = ("free",)
CORR_PAIRS = (("c_p", "m1"), ("c_p", "m2"), ("c_p", "p0"), ("c_e", "e0"), ("c_Omphi", "m2"), ("c_Omphi", "c_Omr"),
              ("chi2", "m2"))
CORR_PLOT_PAIRS = (("c_p", "m1"), ("c_p", "m2"), ("c_e", "e0"), ("c_Omphi", "c_Omr"))
# check_model.py: idx0 coefficients of the CPU free phase fit here (phase_fit.py, job 742217), only to see a response
CHECK_COEFFS = [6.26618, 3.14204, 7.09729, 6.54511]


def signal_row(point):
    """The injection of a grid point as a row in the COL layout."""
    return ovl.signal_array(GRID)[int(point)]


def point_label(point):
    return f"idx{point}"


def injected_value(sig_row, name):
    """Injected value of a fitted parameter: the signal row (chi2 included), or 0 for a deviation coefficient."""
    return DEV_INJ[name] if name in DEV_INJ else float(sig_row[COL[name]])


# --- evaluation stack: an SK_files overlap.py setup --------------------------
SETUP = "rishav"                         # FEW defaults, pad_output + odd_len, AET -> AE, f > 0
GEN = ovl.SETUPS[SETUP]["template"]      # signal and template share it in the rishav setup
DROP_DC = ovl.SETUPS[SETUP]["drop_dc"]   # never use the DC bin in a fit

# --- LM controls (as IMRI_rel_4) -------------------------------------------
DER_ORDER, NDELTA = 6, 12                # SEF stencil
RECOMPUTE_DELTAS_EVERY = 3              # re-scan SEF's stable steps this often
OVERLAP_TARGET = 0.9999999999
LAMBDA0, LM_MAX_ITERS, MAX_INNER, REL_TOL = 1e-6, 1000, 30, 1e-9
LAMBDA_MIN, LAMBDA_MAX, LAMBDA_UP = 1e-12, 1e8, 10.0
REGULARISE = False                      # lm.py option, unused here
# SEF's step search is relative to the parameter value; |value| < NEAR_ZERO[name] searches ZERO_STEPS instead
# (the coefficients start at exactly 0; a = 0 cells would otherwise get ~1e-9 spin steps).
NEAR_ZERO = {**{n: 1e-3 for n in DEV_SLOTS}, "a": 1e-2}
ZERO_STEPS = np.geomspace(1e-4, 1e-9, NDELTA)
ALWAYS_ABSOLUTE = {}

# Physical box a proposed step is pulled back into; phiS, phases and coefficients are unbounded.
PHYS_LO = {"m1": 1e3, "m2": 1.0, "a": -0.999, "p0": 1.0, "e0": 0.0, "qS": 0.0, "chi2": -1.0}
PHYS_HI = {"a": 0.999, "e0": 0.99, "qS": 3.141592653589793, "chi2": 1.0}

COL = ovl.COL
ARGS14 = ovl.ARGS14
