"""Controls and paths: 1PA signal vs 0PA + REL4_1 deviation, EMRI grid, 2nd-generation TDI, A and E.

Signal  : 1PA, (evolve_1PA, evolve_primary, evolve_2PA) = (True, False, False), no deviation.
Template: 0PA, (False, False, False), plus the four REL4_1 coefficients free.

Deviation (SuperKludge_r @ rel_4, few/trajectory/ode/flux.py), X = pdot, edot, Omega_phi, Omega_r:
    X += eta * X_0PA(p, e) * c_X * v,      v = p^-1/2,  eta = m1 m2 / (m1 + m2)^2
i.e. REL5_1 without K. additional_args = [chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included,
c_p, c_e, c_Omphi, c_Omr].

The EMRI settings of the shared code in ../rel5_lm; everything except the deviation is as EMRI_REL5_LM/config.py.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SK_FILES = Path("/scratch/e1583490/SK_files")      # holds overlap.py and data/
OUT_ROOT = HERE / "results"
SEEDS_FILE = OUT_ROOT / "seeds.json"               # make_seeds.py
OLD_BEST_FITS = REPO / "EMRI_1PA_PN_DEV" / "results" / "best_fits.json"   # 0PA and PN fits, same TDI setup
OLD_FISHERS = REPO / "EMRI_1PA_PN_DEV" / "results" / "fisher_at_best"      # their Fishers: {0pa,pn}/fisher_idx{p}.json
EMRI_V3 = REPO / "EMRI_v_3"                        # forms_v3.py, phase_fit_v3.py (CPU seeds)
SUPERKLUDGE = Path("/home/svu/e1583490/packages_to_install/SuperKludge_r")
SUPERKLUDGE_BRANCH = "rel_4"

sys.path.insert(0, str(SK_FILES))
import overlap as ovl                                          # noqa: E402  (SK_files/overlap.py)

# --- case ------------------------------------------------------------------
GRID = "EMRI"
TEMPLATE = "rel4"
POINTS = tuple(str(i) for i in range(25))

SIGNAL_FLAGS = (True, False, False)      # 1PA injection
TEMPLATE_FLAGS = (False, False, False)   # 0PA

# Deviation coefficients in additional_args order (slots 5-8). The signal has none.
DEV_SLOTS = ["c_p", "c_e", "c_Omphi", "c_Omr"]
DEV_INJ = {n: 0.0 for n in DEV_SLOTS}
CPU_FORM = "REL4_1"                      # the EMRI_v_3 form make_seeds.py fits (flux.py on rel_4 is the same form)
FORM_NAME = "REL4_1"                     # in plot titles and the summary
FORM_EQ = "X += η X_0PA c_X v,  v = p^-1/2"

# Sky position free; distance, spin orientation, Phi_theta0 and chi2 at the injected values.
PHYS = ["m1", "m2", "a", "p0", "e0", "qS", "phiS", "Phi_phi0", "Phi_r0"]
FIT_PARAMS = PHYS + DEV_SLOTS

# --- arms ------------------------------------------------------------------
# Seed: the injected parameters, with the REL4_1 coefficients fitted to the 1PA phases at the injection
# (make_seeds.py). "full" climbs at T_FULL; "ladder" runs only when "full" ends below the 0PA best-fit overlap
# (EMRI_1PA_PN_DEV): the deviation is nested at 0, so a fit below it is a failed climb. No prior arm.
T_FULL = 2.5
LADDER = (2.2, 2.3, 2.4, 2.45, 2.47, 2.5)
# "refit" (user, 2026-11-19): StableEMRIFisher had a bug in the m2 derivative (the mass dependence of the distance
# scaling counted twice, claimed Gamma_m2m2 ~1.9x too large, in fact a ~1e-7 effect, see README; fixed upstream in 8a4e992, patched by hand on docs_install_tests).
# The LM Jacobian uses the same derivatives, so the free fits are climbed once more from where they ended, with
# the fixed code -> results/refit/; their Fishers -> results/fisher_at_best_refit/ (case "refit").
ARMS = {"full": (T_FULL,), "ladder": LADDER, "refit": (T_FULL,)}
ACCEPT_FLOOR = "0pa"

# No prior arm here; the shared code reads these names.
PRIOR_WIDTH, PRIOR_DIRS, PRIOR_CENTRE, PRIOR_START, PRIOR_TEXT = {}, {}, {}, {}, {}
CPU_FIT = EMRI_V3 / "results" / "phase_fit_EMRI_idx{point}_REL4_1.json"   # the CPU free fit (EMRI_v_3, job 720974)

# --- Fisher / summary / plot cases -----------------------------------------------
CASES = {"free": ("full", "ladder"), "refit": ("refit",)}

# --- plots (rel5_lm/plots) ------------------------------------------------------------
PLOT_TITLE = "EMRI: 1PA signal, 0PA templates (T = 2.5 yr, 2nd-generation TDI AE, SNR 20)"
CASE_LABEL = {"free": "0PA + REL4_1", "refit": "0PA + REL4_1 (refit, m2 fix)"}
CASE_TITLE = {"free": "free (all 25 free fits)", "refit": "refit (free fits climbed again with the m2 fix)"}
COMPARE_CASES = ("free",)
# correlations in the summary's conditioning table and in plots/extra_dof (no K here)
CORR_PAIRS = (("c_p", "m1"), ("c_p", "m2"), ("c_p", "p0"), ("c_e", "e0"), ("c_Omphi", "m2"), ("c_Omphi", "c_Omr"))
CORR_PLOT_PAIRS = (("c_p", "m1"), ("c_p", "m2"), ("c_e", "e0"), ("c_Omphi", "c_Omr"))
CHECK_COEFFS = [13.793345, 66.495302, 3.155139, 1.498874]   # check_model.py: idx0 CPU free-fit coefficients


def signal_row(point):
    """The injection of a grid point as a row in the COL layout."""
    return ovl.signal_array(GRID)[int(point)]


def point_label(point):
    return f"idx{point}"


def injected_value(sig_row, name):
    """Injected value of a fitted parameter: the signal row, or 0 for a deviation coefficient."""
    return DEV_INJ[name] if name in DEV_INJ else float(sig_row[COL[name]])


# --- evaluation stack: an SK_files overlap.py setup --------------------------
SETUP = "rishav"                         # FEW defaults, pad_output + odd_len, AET -> AE, f > 0:
                                         # the signal SNR is exactly 20
GEN = ovl.SETUPS[SETUP]["template"]      # signal and template share it in the rishav setup
DROP_DC = ovl.SETUPS[SETUP]["drop_dc"]   # never use the DC bin in a fit

# --- LM controls (as EMRI_REL5_LM) -------------------------------------------
DER_ORDER, NDELTA = 6, 12                # SEF stencil
RECOMPUTE_DELTAS_EVERY = 3              # re-scan SEF's stable steps this often
OVERLAP_TARGET = 0.9999999999
LAMBDA0, LM_MAX_ITERS, MAX_INNER, REL_TOL = 1e-6, 1000, 30, 1e-9
LAMBDA_MIN, LAMBDA_MAX, LAMBDA_UP = 1e-12, 1e8, 10.0
REGULARISE = False                      # lm.py option, unused here
# SEF's step search is relative to the parameter value; |value| < NEAR_ZERO[name] searches ZERO_STEPS instead
# (a = 0 cells would otherwise get ~1e-9 spin steps).
NEAR_ZERO = {**{n: 1e-3 for n in DEV_SLOTS}, "a": 1e-2}
ZERO_STEPS = np.geomspace(1e-4, 1e-9, NDELTA)
ALWAYS_ABSOLUTE = {}

# Physical box a proposed step is pulled back into; phiS, phases and coefficients are unbounded.
PHYS_LO = {"m1": 1e3, "m2": 1.0, "a": -0.999, "p0": 1.0, "e0": 0.0, "qS": 0.0}
PHYS_HI = {"a": 0.999, "e0": 0.99, "qS": 3.141592653589793}

COL = ovl.COL
ARGS14 = ovl.ARGS14
