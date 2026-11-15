# IMRI_REL5_LM — 1PA signal vs 0PA + REL5_1 deviation on the IMRI grid: LM fits, priors, Fisher, critical SNR

Same study as `EMRI_REL5_LM` on the SK_files IMRI grid (m1 = 1e6, m2 = 1e3, T = 1 yr, dt = 10 s). The code is the
shared package `../rel5_lm` (see its README); this folder holds the IMRI settings (`config.py`), entry scripts,
batch scripts, results and plots.

## 1. Setup

| item | value |
|---|---|
| signal | 1PA SuperKludge, no deviation |
| template | 0PA + REL5_1: `X += eta X_0PA (c_X v + K v^4)`, X = pdot, edot, Ω_φ, Ω_r (flux.py, SuperKludge_r @ `PN_v_3`) |
| fitted (14) | m1, m2, a, p0, e0, qS, phiS, Φ_φ0, Φ_r0 + c_p, c_e, c_Ωφ, c_Ωr, K |
| data | 25 grid points (idx = 5·e0_index + a_index, a ∈ {−0.9, −0.5, 0, +0.5, +0.9}, e0 ∈ {0.1 … 0.5}), 2nd-generation TDI A+E, DC bin dropped, "rishav" setup |
| 0PA / PN references | `baseline/` = IMRI_1PA_PN_DEV best fits and Fishers (branch `IMRI_1PA_Dev`) |

## 2. Files

| file | what |
|---|---|
| `config.py` | IMRI settings: paths, grid, arms, prior settings, cases, plot text, LM controls |
| `_setup.py` + `run_lm.py`, `fisher_at_best.py`, `make_summary.py`, `make_seeds.py`, `check_model.py`, `make_plots.py` | entry points of `../rel5_lm` |
| `batch_lm.sh` (full + ladder fallback), `batch_ladder.sh` (ladder only), `batch_prior.sh` (`ARM=prior` / `prior_2`), `batch_fisher.sh` (`CASE=…`), `batch_check.sh` | PBS scripts |
| `baseline/` | 0PA and PN reference fits and Fishers |
| `results/{full,ladder,prior,prior_2}/lm_idx{p}.json` | LM fits (each with its full iteration history) |
| `results/fisher_at_best{,_prior,_prior_2}/` | Fishers at the best fit of each case (prior cases: data + prior F) |
| `results/summary{,_prior,_prior_2}.md` | fits, conditioning, critical SNR per point |
| `plots/`, `plots_prior/`, `plots_prior_2/`, `plots_compare/` | plots per case; the three cases side by side |
| `logs/` | job logs (`logs/old_prior2_u1only/`: a superseded prior_2 run along u1 only) |

## 3. Runs

| arm | points | what |
|---|---|---|
| full | 25 | LM from the seed (injected physics + at-injection CPU coefficients) at T = 1 yr |
| ladder | idx4, 9, 14, 19, 24 (a = +0.9) | T = 0.95, 0.975, 0.99, 1 yr: "full" ended below the 0PA overlap there |
| prior | 25 | start = CPU free phase fit, Gaussian prior on the coefficients, k = 1 along u1 (flattest direction) |
| prior_2 | 25 | the same with k = 0.01 along u1 and w_m2 (the combination m2 regresses on) |

Each prior is centred on the CPU free-fit coefficients and built from the data Fisher at the start (`rel5_lm/prior.py`).

## 4. Results (`plots_compare/compare_cases.md`, `plots/tables/prior_arms.md`)

r = |b_0PA| / |b_case| (r > 1: closer to the injection than 0PA).

| | free | prior (k = 1, u1) | prior_2 (k = 0.01, u1 + w_m2) |
|---|---|---|---|
| median r m1 / m2 / a / p0 / e0 | 1.86 / 0.68 / 1.79 / 1.94 / 1.28 | 2.20 / 0.41 / 1.60 / 1.41 / 1.44 | 1.77 / 1.17 / 6.44 / 2.84 / 1.09 |
| median worst r | 0.31 | 0.29 | 0.87 |
| points with all five r ≥ 1 | 7/25 | 7/25 | 7/25 |
| median 1 − O | 6.0e-6 | 6.5e-6 | 1.8e-5 |
| ρ_crit nD 90 %: median (min) | 92 (19) | 92 (19) | 43 (9.1) |
| ρ_crit 1D 90 %: median (min) | 621 (119) | 472 (105) | 64 (9.9) |
| max 1D \|b\|/σ: median (max) | 0.05 (0.28) | 0.07 (0.31) | 0.51 (3.3) |
| median σ/σ_0PA m1 / m2 / a / p0 / e0 | 140 / 401 / 58 / 96 / 34 | 105 / 365 / 54 / 86 / 32 | 9.9 / 4.3 / 15.5 / 13 / 9.2 |

* The free REL5_1 fits beat the 0PA overlap everywhere (with the ladder at a = +0.9) but leave m2 and, at a = +0.9,
  the spin further from the injection than 0PA; only 7/25 points improve all five intrinsic parameters.
* prior (k = 1) changes almost nothing. prior_2 roughly halves the bias in the median and makes σ 10–100× tighter,
  so the bias becomes measurable: ρ_crit < 20 at idx4, 9, 11, 14, 19, 24.
* No prior direction fixes the a = +0.9 spin bias (also seen in the CPU screens of `EMRI_v_3`).

## 5. Known issues

* The IMRI source distances come from the SK_files table and give a signal SNR of 19.80–20.62 in this TDI setup
  (EMRI: 20.000). Every "SNR 20" σ, bias/σ and ρ_crit here is therefore off by up to 3 % at those points, the same
  for 0PA, PN and REL5_1 (the baseline has the same SNRs). Not corrected.
* The Fishers are positive definite but near-singular (Jacobi-rescaled smallest eigenvalue 1e-13 … 1e-10).
