# IMRI_LEAD7_LM — 1PA signal vs 0PA + LEAD7_CO deviation on the IMRI grid: prior LM fits

Started 2026-11-16 to fix the a = +0.9 bias that REL5_1 leaves (`IMRI_REL5_LM`). The code is the shared package
`../rel5_lm`; this folder holds the settings (`config.py`), entry scripts, batch scripts, results and logs.

## 1. The deviation (SuperKludge_r branch `LEAD7_CO`, `few/trajectory/ode/flux.py`, uncommitted edit)

    X += eta · L_X(p, e) · (C_X + D_X v^3),   X = pdot, edot, Omega_phi, Omega_r,   v = p^-1/2
    L_pdot = (1−e²)^1.5 (8 + 7e²) / p^3.5,   L_edot = e (1−e²)^1.5 (304 + 121e²) / p^4.5,   L_Omphi = L_Omr = (1−e²)^1.5 / p²
    additional_args[5:12] = C_p, C_e, C_Om (both frequencies), D_p, D_e, D_Omphi, D_Omr

Why this form: `EMRI_v_3/README.md` §3 (CPU screens: the 1PA / 0PA ratio at a = +0.9 changes sign and rises steeply
near plunge, each rate differently; only forms with a v^3 coefficient per rate keep the spin unbiased; the two
frequencies can share the amplitude but not the v^3 coefficient). flux.py was checked against `forms_v3.py`
(identical phases; zero coefficients = 0PA) and through the waveform (`logs/check_model.log`, all PASS).

## 2. Setup

| item | value |
|---|---|
| signal / template | 1PA SuperKludge / 0PA + LEAD7_CO, 16 fitted parameters (9 physical + 7 coefficients) |
| data | T = 1 yr, dt = 10 s, 2nd-generation TDI A+E, DC bin dropped, "rishav" setup |
| points | the 9 with a CPU LEAD7_CO fit: idx4, 9, 14, 19, 24 (a = +0.9) and idx0, 3, 7, 12 (controls) |
| 0PA / PN references | `IMRI_REL5_LM/baseline/` (0PA and PN fits and Fishers) |

## 3. Steps

| step | script / job | output |
|---|---|---|
| wiring check + Fisher and gradient at each start (the CPU free phase fit) | `batch_start.sh`, job 720125 | `logs/check_model.log`, `results/start_fisher/` |
| degenerate directions and linear scan of prior settings (CPU) | `python prior_scan.py` | `results/prior_scan.md` |
| LM with the prior | `batch_prior.sh`, jobs 720143–720145 | `results/prior/lm_idx{p}.json`, `logs/prior_idx{p}.log` |
| Fisher at the fits + summary (not run yet) | `batch_fisher.sh` | `results/fisher_at_best_prior/`, `results/summary_prior.md` |

## 4. The prior (`config.py`, `rel5_lm/prior.py`)

The coefficients have 2–3 flat modes at every point and loosen each intrinsic parameter 16–1400× (m2 most). Each
intrinsic parameter X slides along its own coefficient combination w_X = Σ_cc⁻¹ Σ_c,X. The prior pins those five
combinations (w_m1, w_m2, w_a, w_p0, w_e0) at width k = 0.3 data σ, centred on the CPU free-fit coefficients; the
two remaining coefficient directions stay free. F is built once from the data Fisher at the start and held fixed.
Linear prediction (one Gauss–Newton step from the start): 5/9 points with all five r ≥ 1 (no prior: 0/9); the CPU starts fit the real waveform poorly here (1 − O 6e-5 … 1.3e-2), so one linear step is a rough guide.

## 5. Results

LM runs in progress.

## 6. Not done here

* Free (no-prior) climbs: `full` / `ladder` arms are defined but need `results/seeds.json` (not made).
* The other 16 grid points: no CPU LEAD7_CO fit yet (`EMRI_v_3/phase_fit_v3.py` checks for branch PN_v_3).
* Plots: `rel5_lm/plots` still labels the template "REL5_1".
