"""Controls and paths: 1PA signal vs 0PA + REL5_1 deviation, IMRI grid, 2nd-generation TDI, A and E.

The IMRI settings of the shared code in ../rel5_lm (SK_files IMRI grid: m1 1e6, m2 1e3, T 1 yr, dt 10, as the
IMRI_1PA_PN_DEV baseline on branch IMRI_1PA_Dev). EMRI_REL5_LM/config.py is the same with the EMRI values.

Signal  : 1PA, (evolve_1PA, evolve_primary, evolve_2PA) = (True, False, False), no deviation.
Template: 0PA, (False, False, False), plus the five REL5_1 coefficients free.

Deviation (SuperKludge_r @ PN_v_3, few/trajectory/ode/flux.py), X = pdot, edot, Omega_phi, Omega_r:
    X += eta * X_0PA(p, e) * (c_X * v + K * v^4),      v = p^-1/2,  eta = m1 m2 / (m1 + m2)^2
additional_args = [chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included, c_p, c_e, c_Omphi, c_Omr, K].
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SK_FILES = Path("/scratch/e1583490/SK_files")      # holds overlap.py and data/
OUT_ROOT = HERE / "results"
SEEDS_FILE = OUT_ROOT / "seeds.json"               # make_seeds.py
OLD_BEST_FITS = HERE / "baseline" / "best_fits.json"   # IMRI_1PA_PN_DEV 0PA and PN fits (git show IMRI_1PA_Dev:...)
OLD_FISHERS = HERE / "baseline" / "fisher_at_best"      # their Fishers: {0pa,pn}/fisher_idx{p}.json
EMRI_V3 = HERE.parent / "EMRI_v_3"                 # forms_v3.py, phase_fit_v3.py (CPU seeds)
SUPERKLUDGE = Path("/home/svu/e1583490/packages_to_install/SuperKludge_r")
SUPERKLUDGE_BRANCH = "PN_v_3"

sys.path.insert(0, str(SK_FILES))
import overlap as ovl                                          # noqa: E402  (SK_files/overlap.py)

# --- case ------------------------------------------------------------------
GRID = "IMRI"
TEMPLATE = "rel5"
POINTS = tuple(str(i) for i in range(25))

SIGNAL_FLAGS = (True, False, False)      # 1PA injection
TEMPLATE_FLAGS = (False, False, False)   # 0PA

# Deviation coefficients in additional_args order (slots 5-9). The signal has none.
DEV_SLOTS = ["c_p", "c_e", "c_Omphi", "c_Omr", "K"]
DEV_INJ = {n: 0.0 for n in DEV_SLOTS}

# Sky position free; distance, spin orientation, Phi_theta0 and chi2 at the injected values.
PHYS = ["m1", "m2", "a", "p0", "e0", "qS", "phiS", "Phi_phi0", "Phi_r0"]
FIT_PARAMS = PHYS + DEV_SLOTS

# --- arms ------------------------------------------------------------------
# Seed: the injected parameters, with the REL5_1 coefficients fitted to the 1PA phases at the injection
# (make_seeds.py). "full" climbs at T_FULL; "ladder" runs only when "full" ends below the 0PA best-fit overlap
# (IMRI_1PA_PN_DEV): the deviation is nested at 0, so a fit below it is a failed climb.
T_FULL = 1.0
LADDER = (0.95, 0.975, 0.99, 1.0)     # IMRI_1PA_PN_DEV: a = +0.9 needed rungs this close to the plunge
ARMS = {"full": (T_FULL,), "ladder": LADDER, "reseed": (T_FULL,),    # reseed: run_lm.py --coeff-seed-from
        "prior": (T_FULL,), "prior_ladder": LADDER,                    # prior: run_lm.py --arm prior
        "prior_2": (T_FULL,), "prior_2_ladder": LADDER}                # prior_2: run_lm.py --arm prior_2

# --- prior arm (user, 2026-11-13) --------------------------------------------
# For the points where REL5_1 left some intrinsic |bias| above 0PA's (r < 1 in m1, m2, a, p0 or e0): start from the
# CPU free phase fit (EMRI_v_3/phase_fit_v3.py, form REL5_1; qS, phiS at the injection) and climb with a Gaussian
# prior on the deviation coefficients along their flattest direction, centred on the CPU coefficients:
#   Sigma_cc = coefficient block of G^-1 at the start (physical parameters marginalised), D = diag(Sigma_cc)^1/2,
#   R = D^-1 Sigma_cc D^-1 (correlation), (lam_max, u) its largest eigenpair,
#   F_cc = D^-1 u u^T D^-1 / lam_max   (prior width along u = the data's own sigma there)
# built at the first rung of an arm and held fixed for its other rungs. "prior_ladder" runs if "prior" ends below 0PA.
# Prior width along u, in units of the data sigma there: F_cc -> F_cc / k^2. "prior" (k = 1) left the coefficients
# free to drift; the earlier slides were only 0.002-0.09 sigma along u, so "prior_2" (user, 2026-11-14) narrows it to
# k = 0.01, which in the linear picture keeps k^2/(1 + k^2) ~ 1e-4 of the slide along u (k = 1 kept 1/2).
PRIOR_WIDTH = {"prior": 1.0, "prior_2": 0.01}
# Coefficient directions each arm constrains, each with its own rank-1 term of width k data sigmas:
#   "u1"   the flattest direction above (largest eigenvector of R)
#   "w_m2" the combination m2 regresses on, w = Sigma_cc^-1 Sigma_c,m2: pinning it removes m2's linear dependence on
#          the coefficients (user, 2026-11-14: a linear scan around the free fits found u1 alone leaves m2 worse than
#          0PA, u1 + w_m2 does not; no direction fixes the a = +0.9 spin bias)
# Both arms run at all 25 points (user, 2026-11-14); the CPU REL5_1 fits for idx5, 11, 14-17, 20-24 were made for them.
PRIOR_DIRS = {"prior": ("u1",), "prior_2": ("u1", "w_m2")}
PRIOR_CENTRE = {"prior": "free", "prior_2": "free"}            # CPU_FIT block whose coefficients are the centre
PRIOR_START = {"prior": "cpu_free", "prior_2": "cpu_free"}     # start: the CPU free fit
PRIOR_TEXT = {"prior": "k = 1 along u1", "prior_2": "k = 0.01 along u1 and w_m2"}
CPU_FIT = EMRI_V3 / "results" / "phase_fit_IMRI_idx{point}_REL5_1.json"   # its "free" block
ACCEPT_FLOOR = "0pa"

# --- Fisher / summary / plot cases (user, 2026-11-15) ---------------------------
# Each case is the best (highest-overlap) fit over its arms. For a prior case the Fisher used for sigma, bias/sigma
# and the critical SNR is the data Fisher + the prior's F_cc (fisher_at_best.py stores both). Scripts pick the case
# from the environment (rel5_lm/cases.py): REL5_CASE=prior python make_summary.py (default "free").
CASES = {"free": ("full", "ladder"), "prior": ("prior", "prior_ladder"), "prior_2": ("prior_2", "prior_2_ladder")}

# --- plots (rel5_lm/plots) ------------------------------------------------------------
PLOT_TITLE = "IMRI: 1PA signal, 0PA templates (T = 1 yr, 2nd-generation TDI AE, SNR 20)"
CASE_LABEL = {"free": "0PA + REL5_1", "prior": "0PA + REL5_1, prior k=1 (u1)",
              "prior_2": "0PA + REL5_1, prior_2 k=0.01 (u1, w_m2)"}
CASE_TITLE = {}                                                 # panel titles in plots_compare (default: the name)
COMPARE_CASES = ("free", "prior", "prior_2")
CHECK_COEFFS = [6.95995, 5.53059, 3.87243, 3.82335, 67.1281]    # check_model.py: idx0 CPU free-fit coefficients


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

# --- LM controls (as EMRI_1PA_freq) -----------------------------------------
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
