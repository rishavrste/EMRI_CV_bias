"""Controls and paths: 1PA signal vs 0PA + LEAD7_CO deviation, IMRI grid, 2nd-generation TDI, A and E.

Signal  : 1PA, (evolve_1PA, evolve_primary, evolve_2PA) = (True, False, False), no deviation.
Template: 0PA, (False, False, False), plus the seven LEAD7_CO coefficients free.

Deviation (SuperKludge_r @ LEAD7_CO, few/trajectory/ode/flux.py), X = pdot, edot, Omega_phi, Omega_r:
    X += eta * L_X(p, e) * (C_X + D_X * v^3),      v = p^-1/2,  eta = m1 m2 / (m1 + m2)^2
    L_pdot = (1-e^2)^1.5 (8 + 7e^2) / p^3.5,  L_edot = e (1-e^2)^1.5 (304 + 121e^2) / p^4.5,
    L_Omphi = L_Omr = (1-e^2)^1.5 / p^2;  one amplitude C_Om for both frequencies
additional_args = [chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included,
                   C_p, C_e, C_Om, D_p, D_e, D_Omphi, D_Omr].

The IMRI settings of the shared code in ../rel5_lm (SK_files IMRI grid: m1 1e6, m2 1e3, T 1 yr, dt 10 s).
EMRI_LEAD7_LM/config.py is the same with the EMRI values.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SK_FILES = Path("/scratch/e1583490/SK_files")      # holds overlap.py and data/
OUT_ROOT = HERE / "results"
SEEDS_FILE = OUT_ROOT / "seeds.json"               # not made: only the prior arm (CPU free-fit start) is run here
OLD_BEST_FITS = REPO / "IMRI_REL5_LM" / "baseline" / "best_fits.json"    # IMRI_1PA_PN_DEV 0PA and PN fits, same TDI setup
OLD_FISHERS = REPO / "IMRI_REL5_LM" / "baseline" / "fisher_at_best"       # their Fishers: {0pa,pn}/fisher_idx{p}.json
EMRI_V3 = REPO / "EMRI_v_3"                        # forms_v3.py, phase_fit_v3.py (CPU fits: prior starts / centres)
SUPERKLUDGE = Path("/home/svu/e1583490/packages_to_install/SuperKludge_r")
SUPERKLUDGE_BRANCH = "LEAD7_CO"

sys.path.insert(0, str(SK_FILES))
import overlap as ovl                                          # noqa: E402  (SK_files/overlap.py)

# --- case ------------------------------------------------------------------
GRID = "IMRI"
TEMPLATE = "lead7_co"
POINTS = tuple(str(i) for i in range(25))
# Points with a CPU LEAD7_CO phase fit (EMRI_v_3, job 720077): the five a = +0.9 points and four controls.
CPU_POINTS = ("4", "9", "14", "19", "24", "0", "3", "7", "12")

SIGNAL_FLAGS = (True, False, False)      # 1PA injection
TEMPLATE_FLAGS = (False, False, False)   # 0PA

# Deviation coefficients in additional_args order (slots 5-11). The signal has none.
DEV_SLOTS = ["C_p", "C_e", "C_Om", "D_p", "D_e", "D_Omphi", "D_Omr"]
DEV_INJ = {n: 0.0 for n in DEV_SLOTS}

# Sky position free; distance, spin orientation, Phi_theta0 and chi2 at the injected values.
PHYS = ["m1", "m2", "a", "p0", "e0", "qS", "phiS", "Phi_phi0", "Phi_r0"]
FIT_PARAMS = PHYS + DEV_SLOTS

# --- arms ------------------------------------------------------------------
# "prior": one climb at T_FULL from the CPU free phase fit with a Gaussian prior on the coefficients (below);
# "prior_ladder" runs only if "prior" ends below the 0PA best-fit overlap (the deviation is nested at 0, so a fit
# below it is a failed climb). "full" / "ladder" (free climbs from results/seeds.json) are defined but not run.
T_FULL = 1.0
LADDER = (0.95, 0.975, 0.99, 1.0)     # IMRI_1PA_PN_DEV: a = +0.9 needed rungs this close to the plunge
ARMS = {"full": (T_FULL,), "ladder": LADDER, "prior": (T_FULL,), "prior_ladder": LADDER}
ACCEPT_FLOOR = "0pa"

# --- prior arm (user, 2026-11-16) --------------------------------------------
# The CPU flatness check (EMRI_v_3/README.md) found LEAD8_3 flatter than REL5_1, whose free LM fits drifted along
# their flat directions; LEAD7_CO is therefore climbed with a prior from the start. Start = the CPU free phase fit
# (EMRI_v_3/phase_fit_v3.py, LEAD7_CO; qS, phiS at the injection), centre = its coefficients, F from the data Fisher
# at the start (rel5_lm/prior.py). The directions and the width come from prior_scan.py on the start Fishers
# (start_fisher.py): results/prior_scan.md.
# prior_scan.py (2026-11-16, results/prior_scan.md): the coefficients have 2-3 flat modes and each intrinsic parameter
# slides along its own coefficient combination w_X = Sigma_cc^-1 Sigma_c,X. The prior pins those five combinations
# (the two remaining coefficient directions stay free) at width k = 0.3 data sigma; linear prediction:
# all five r >= 1 at 5/9 points (no prior: 0/9; the best setting of the scan), 1 - O <= 2e-4.
PRIOR_WIDTH = {"prior": 0.3}
PRIOR_DIRS = {"prior": ("w_m1", "w_m2", "w_a", "w_p0", "w_e0")}
PRIOR_CENTRE = {"prior": "free"}                               # block of CPU_FIT whose coefficients are mu
PRIOR_START = {"prior": "cpu_free"}                            # start: the CPU free fit
PRIOR_TEXT = {"prior": "k = 0.3 along w_m1, w_m2, w_a, w_p0, w_e0, centred on the CPU free-fit coefficients"}
CPU_FIT = EMRI_V3 / "results" / "phase_fit_IMRI_idx{point}_LEAD7_CO.json"   # its "free" block

# --- Fisher / summary / plot cases ---------------------------------------------
# Each case is the best (highest-overlap) fit over its arms. For the prior case the Fisher used for sigma, bias/sigma
# and the critical SNR is the data Fisher + the prior's F (fisher_at_best.py stores both). Scripts pick the case
# from the environment (rel5_lm/cases.py): REL5_CASE=prior python make_summary.py.
CASES = {"prior": ("prior", "prior_ladder")}

# --- plots (rel5_lm/plots) ------------------------------------------------------------
PLOT_TITLE = "IMRI: 1PA signal, 0PA templates (T = 1 yr, 2nd-generation TDI AE, SNR 20)"
CASE_LABEL = {"prior": "0PA + LEAD7_CO, prior k=0.3 (w_m1, w_m2, w_a, w_p0, w_e0)"}
CASE_TITLE = {}
COMPARE_CASES = ("prior",)
# correlations in the summary's conditioning table and in plots/extra_dof (the trades found on the CPU: the
# frequency amplitude against m2, the radial-frequency v^3 coefficient against the spin)
CORR_PAIRS = (("C_Om", "m2"), ("C_p", "m1"), ("D_p", "m1"), ("D_Omr", "a"), ("D_Omphi", "a"), ("C_e", "e0"), ("D_Omphi", "D_Omr"))
CORR_PLOT_PAIRS = (("C_Om", "m2"), ("C_p", "m1"), ("D_Omr", "a"), ("D_Omphi", "D_Omr"))
CHECK_COEFFS = [-6.55309, 7.51636, 3.44734, -713.353, -1191.34, 55.1512, -11.8597]   # check_model.py: idx0 CPU free fit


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
                                         # (IMRI: signal SNR 19.80-20.62, see IMRI_REL5_LM/README.md)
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
