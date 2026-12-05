"""IMRI settings: 1PA signal vs 0PA + HYB4 deviation, 2nd-generation TDI, A and E (shared code in ../hyb4).

Signal  : 1PA, (evolve_1PA, evolve_primary, evolve_2PA) = (True, False, False), no deviation.
Template: 0PA, (False, False, False), plus the four HYB4 coefficients free (v = p^-1/2, v* = 0.35):
    F5 = v cos(beta) + (v^5 / v*^4) sin(beta)
    pdot, edot        += eta * X_0PA(p, e) * c_X * F5
    Omega_phi, Omega_r += eta * Omega_0PA(p, e) * [c_Om * v * cos(beta) + c_p * (v^5 / v*^4) * sin(beta)]
additional_args = [chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included, c_p, c_e, c_Om, beta].
Importing this module installs the HYB4 deviation into SuperKludgeFlux (hyb4/deviation.py); flux.py is not edited.
EMRI_HYB4/config.py is the same with the EMRI values (SK_files IMRI grid: m1 1e6, m2 1e3, T 1 yr).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(1, str(REPO))
from hyb4.deviation import NAMES, install                    # noqa: E402

SK_FILES = Path("/scratch/e1583490/SK_files")      # holds overlap.py (grid, response, inner product)
OUT_ROOT = HERE / "results"
BASELINE_FITS = HERE / "baseline" / "best_fits_0pa.json"   # 0PA best fits, same TDI setup (IMRI_1PA_PN_DEV)
BASELINE_FISHERS = HERE / "baseline" / "fisher_0pa"        # their Fishers, fisher_idx{p}.json
SUPERKLUDGE = Path("/home/svu/e1583490/packages_to_install/SuperKludge_r")
# The HYB4 override replaces flux.py's deviation but uses its 0PA and 1PA rates; this branch has PN_v_3's 0PA and 1PA
# rates, and its flux.py must stay unchanged while jobs run.
SUPERKLUDGE_BRANCH = "1PA_rel_4"

sys.path.insert(0, str(SK_FILES))
import overlap as ovl                                          # noqa: E402  (SK_files/overlap.py)

install()

# --- case ------------------------------------------------------------------
GRID = "IMRI"
POINTS = tuple(str(i) for i in range(25))

SIGNAL_FLAGS = (True, False, False)      # 1PA injection
TEMPLATE_FLAGS = (False, False, False)   # 0PA

DEV_SLOTS = list(NAMES)                  # c_p, c_e, c_Om, beta: additional_args[5:9]
DEV_INJ = {n: 0.0 for n in DEV_SLOTS}

# Sky position free; distance, spin orientation, Phi_theta0 and chi2 at the injected values.
PHYS = ["m1", "m2", "a", "p0", "e0", "qS", "phiS", "Phi_phi0", "Phi_r0"]
FIT_PARAMS = PHYS + DEV_SLOTS

# --- CPU seeds (hyb4/seeds.py) -----------------------------------------------
# SEED_FREE_FIT: after the at-injection phase fit, also free m1, m2, a, p0, e0 and the two phases (11 parameters).
SEED_FREE_FIT = True

# --- arms ------------------------------------------------------------------
# "full" climbs at T_FULL from the seed; "ladder" runs only when "full" ends below the 0PA best-fit overlap.
T_FULL = 1.0
LADDER = (0.95, 0.975, 0.99, 1.0)     # IMRI_1PA_PN_DEV: a = +0.9 needed rungs this close to the plunge
ARMS = {"full": (T_FULL,), "ladder": LADDER}

# check_model.py: non-zero HYB4 coefficients (c_p, c_e, c_Om must be non-zero so that beta has an effect)
CHECK_COEFFS = [5.0, 10.0, 4.0, 0.5]


def signal_row(point):
    """The injection of a grid point as a row in the COL layout."""
    return ovl.signal_array(GRID)[int(point)]


def point_label(point):
    return f"idx{point}"


def injected_value(sig_row, name):
    """Injected value of a fitted parameter: the signal row, or 0 for a deviation coefficient."""
    return DEV_INJ[name] if name in DEV_INJ else float(sig_row[COL[name]])


# --- evaluation stack: an SK_files overlap.py setup --------------------------
SETUP = "rishav"                         # FEW defaults, pad_output + odd_len, AET -> AE, f > 0: signal SNR exactly 20
GEN = ovl.SETUPS[SETUP]["template"]      # signal and template share it in the rishav setup
DROP_DC = ovl.SETUPS[SETUP]["drop_dc"]   # never use the DC bin in a fit

# --- LM controls -------------------------------------------------------------
DER_ORDER, NDELTA = 6, 12                # SEF stencil
RECOMPUTE_DELTAS_EVERY = 3               # re-scan SEF's stable steps this often
OVERLAP_TARGET = 0.9999999999
LAMBDA0, LM_MAX_ITERS, MAX_INNER, REL_TOL = 1e-6, 1000, 30, 1e-9
LAMBDA_MIN, LAMBDA_MAX, LAMBDA_UP = 1e-12, 1e8, 10.0
# SEF's step search is relative to the parameter value; |value| < NEAR_ZERO[name] searches ZERO_STEPS instead
# (covers c_p, c_e, c_Om, beta near 0 at 1e-3, and a = 0 cells at 1e-2).
NEAR_ZERO = {**{n: 1e-3 for n in DEV_SLOTS}, "a": 1e-2}
ZERO_STEPS = np.geomspace(1e-4, 1e-9, NDELTA)

# Physical box a proposed step is pulled back into; phiS, phases and coefficients are unbounded.
PHYS_LO = {"m1": 1e3, "m2": 1.0, "a": -0.999, "p0": 1.0, "e0": 0.0, "qS": 0.0}
PHYS_HI = {"a": 0.999, "e0": 0.99, "qS": 3.141592653589793}

COL = ovl.COL
ARGS14 = ovl.ARGS14
