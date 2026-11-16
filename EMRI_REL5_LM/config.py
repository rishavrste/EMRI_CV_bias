"""Controls and paths: 1PA signal vs 0PA + REL5_1 deviation, EMRI grid, 2nd-generation TDI, A and E.

Signal  : 1PA, (evolve_1PA, evolve_primary, evolve_2PA) = (True, False, False), no deviation.
Template: 0PA, (False, False, False), plus the five REL5_1 coefficients free.

Deviation (SuperKludge_r @ PN_v_3, few/trajectory/ode/flux.py), X = pdot, edot, Omega_phi, Omega_r:
    X += eta * X_0PA(p, e) * (c_X * v + K * v^4),      v = p^-1/2,  eta = m1 m2 / (m1 + m2)^2
additional_args = [chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included, c_p, c_e, c_Omphi, c_Omr, K].

The EMRI settings of the shared code in ../rel5_lm (IMRI_REL5_LM/config.py is the same with the IMRI values).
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
EMRI_V3 = REPO / "EMRI_v_3"                        # forms_v3.py, phase_fit_v3.py (CPU seeds, prior starts / centres)
SUPERKLUDGE = Path("/home/svu/e1583490/packages_to_install/SuperKludge_r")
SUPERKLUDGE_BRANCH = "PN_v_3"

sys.path.insert(0, str(SK_FILES))
import overlap as ovl                                          # noqa: E402  (SK_files/overlap.py)

# --- case ------------------------------------------------------------------
GRID = "EMRI"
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
# (EMRI_1PA_PN_DEV): the deviation is nested at 0, so a fit below it is a failed climb.
T_FULL = 2.5
LADDER = (2.2, 2.3, 2.4, 2.45, 2.47, 2.5)
ARMS = {"full": (T_FULL,), "ladder": LADDER, "reseed": (T_FULL,),    # reseed: run_lm.py --coeff-seed-from
        "prior_1": (T_FULL,), "prior_1_ladder": LADDER,        # run_lm.py --arm prior_1
        "prior_2": (T_FULL,), "prior_2_ladder": LADDER}              # run_lm.py --arm prior_2
ACCEPT_FLOOR = "0pa"

# --- prior arm (user, 2026-11-15) --------------------------------------------
# For the points where the CPU free phase fit (EMRI_v_3/phase_fit_v3.py, REL5_1) has all five intrinsic r >= 1 but
# the "full" LM fit does not: start from the CPU free fit (qS, phiS at the injection) and climb with a Gaussian prior
# on the deviation coefficients, centred on the CPU coefficients, in every coefficient direction ("all5"):
#   Sigma_cc = coefficient block of G^-1 at the start (physical parameters marginalised),
#   F_cc = Sigma_cc^-1 / k^2        (width k data sigmas in every direction)
# built at the first rung of the arm and held fixed for its other rungs; "prior_1_ladder" runs if "prior_1"
# ends below the 0PA floor. A linear scan with the "full" Fishers predicted all five r >= 1 at these points for
# k = 0.1 at a cost dchi2 <= 0.01 (SNR 20). The rank-1 directions "u1", "w_m2" of IMRI_REL5_LM are available too.
# Run at the 9 points where the CPU fit beats the LM one (2, 3, 6, 7, 8, 10, 13, 17, 20); started at the other 16 for
# comparison and cancelled (user, 2026-11-15): the 4 started are in results/prior_1_other_points/.
# "prior_2" (user, 2026-11-15): the same all5 prior, k = 0.3, centred on the CPU *at-injection* coefficients (the phase
# fit with m1, m2, a, p0, e0 held at the injection = the free LM seeds, results/seeds.json), started from the free LM
# best fit ("full") so that the prior is built where the linear scan predicted it: all five r >= 1 at 19/25 points
# (fails idx4, 9, 14, 15, 21, 24), dchi2 <= 0.35 at SNR 20. Run at all 25 points.
# CALIBRATION TEST (user, 2026-11-15): the centre is fitted with the physical parameters held at the injection, so it
# carries knowledge of the true source; read prior_2 as an injection-informed upper bound, not a usable analysis.
# The physical parameters themselves have no prior.
PRIOR_WIDTH = {"prior_1": 0.1, "prior_2": 0.3}
PRIOR_DIRS = {"prior_1": ("all5",), "prior_2": ("all5",)}
PRIOR_CENTRE = {"prior_1": "free", "prior_2": "at_injection"}   # block of CPU_FIT whose coefficients are mu
PRIOR_START = {"prior_1": "cpu_free", "prior_2": "full"}        # CPU free fit, or the free LM ("full") best fit
PRIOR_TEXT = {"prior_1": "all5 prior, k = 0.1, centred on the CPU free-fit coefficients",
              "prior_2": "all5 prior, k = 0.3, centred on the CPU at-injection coefficients"}
CPU_FIT = EMRI_V3 / "results" / "phase_fit_EMRI_idx{point}_REL5_1.json"   # its "free" block

# --- Fisher / summary / plot cases (user, 2026-11-15) ---------------------------
# Each case is the best (highest-overlap) fit over its arms. For the prior case the Fisher used for sigma, bias/sigma
# and the critical SNR is the data Fisher + the prior's F_cc (fisher_at_best.py stores both). Scripts pick the case
# from the environment (rel5_lm/cases.py): REL5_CASE=prior_1 python make_summary.py (default "free").
CASES = {"free": ("full", "ladder"), "prior_1": ("prior_1", "prior_1_ladder"),
         "prior_2": ("prior_2", "prior_2_ladder")}
# "combined" (user, 2026-11-15): the prior_1 fit at the points where the CPU fit beats the free LM one, the free
# fit everywhere else. A plotting / summary case only: it has no arms of its own.
COMBINED_PRIOR = ("2", "3", "6", "7", "8", "10", "13", "17", "20")
COMBINED_ARM_CASE = "prior_1"

# --- plots (rel5_lm/plots) ------------------------------------------------------------
PLOT_TITLE = "EMRI: 1PA signal, 0PA templates (T = 2.5 yr, 2nd-generation TDI AE, SNR 20)"
CASE_LABEL = {"free": "0PA + REL5_1", "prior_1": "0PA + REL5_1, prior_1 (all5 k=0.1, CPU free centre)",
              "prior_2": "0PA + REL5_1, prior_2 (all5 k=0.3, CPU at-injection centre)",
              "combined": "0PA + REL5_1, combined (free ×16, prior_1 ×9)"}
CASE_TITLE = {"free": "free (all 25 free fits)", "combined": "combined (free ×16, prior_1 ×9)",
              "prior_2": "prior_2 (calibration: injection-informed centre)"}                    # plots_compare
COMPARE_CASES = ("free", "combined", "prior_2")
CHECK_COEFFS = [0.330241, 11.8206, 1.93908, 1.01968, 62.8424]   # check_model.py: idx0 CPU free-fit coefficients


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
