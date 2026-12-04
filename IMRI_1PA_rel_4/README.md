# IMRI_1PA_rel_4: 2PA signal vs 1PA template + the 1PA-relative rel_4 deviation

rel_4 one order down. On `rel_4` the test was a 1PA signal against 0PA + `X += eta X_0PA c_X v`. Here the signal is
2PA and the template is 1PA with the same deviation built on the template's own 1PA correction (user, 2026-11-30).
IMRI only. First CPU phase fits (`phase_fit.py`), then the GPU waveform LM (user, 2026-11-30: "run LM optimization from
injection itself") with the shared `../rel5_lm` code, copied onto this branch from `EMRI_1PA_DEV` (untracked).

## GPU LM setup

| item | value |
|---|---|
| code | `../rel5_lm` as on EMRI_1PA_DEV, except `model.py`: the template's chi2 comes from the fitted vector when `chi2` is a fit parameter (signal chi2 stays injected; SEF differentiates it as an add_param_args entry, like the coefficients); `run_lm.py`: signal label from `config.SIGNAL_NAME` |
| fit | m1, m2, a, p0, e0, qS, phiS, Phi_phi0, Phi_r0, chi2 + c_p, c_e, c_Omphi, c_Omr; 2nd-generation TDI A, E, rishav setup, DC bin dropped, T 1 yr, dt 10 |
| start | the injection with c = 0 (`make_seeds.py` -> `results/seeds.json`) |
| floor / reference | SK_files LM 1PA-vs-2PA best fits (`data/recovered/lm/..._IMRI_1pa.npy`, chi2 free), re-scored here by `make_baseline.py` -> `results/baseline_1pa.json`. "full" ending below it triggers the T ladder (0.95, 0.975, 0.99, 1 yr) |
| from_1pa arm | (user, 2026-11-30) where full and ladder end below the floor: one climb at T 1 yr from the SK_files 1PA best fit with c = 0 (`starts.floor_theta`, `run_lm.py --arm from_1pa`) -> `results/from_1pa/`; nested, so it ends at or above the floor. `make_lm_table.py` takes the best of the three arms |
| from_cpu arm | (user, 2026-12-01) at the 10 points where from_1pa only reproduced 1PA: one climb at T 1 yr from the CPU free phase fit (job 742217: m1, m2, a, p0, e0, phases, chi2 and c; qS, phiS at the injection; `starts.cpu_start`, `run_lm.py --arm from_cpu`) -> `results/from_cpu/`. Its own overlap target 1 - 1e-13 (`config.ARM_OVERLAP_TARGET`), so it can pass the ~1e-11 floors; the other arms keep 1 - 1e-10. Each result records its `overlap_target` |
| Fisher / plots | `make_baseline_fisher.py`: 10-parameter Fisher (m1 m2 a p0 e0 qS phiS Phi_phi0 Phi_r0 chi2) of plain 1PA at the SK 1PA best fit -> `results/baseline_fisher/1pa/` (the reference; config.REFERENCES = {1pa: 1PA}, no PN reference exists for the 2PA signal). `fisher_at_best.py --case free`: 14-parameter Fisher at the best of full / ladder / from_1pa / from_cpu -> `results/fisher_at_best/`. `make_summary.py` -> `results/summary.md`; `make_plots.py` -> `plots/`. rel5_lm's make_summary.py and plots/ now take the reference list from config.REFERENCES (default 0PA + PN unchanged) |
| check | `check_model.py` (rel5_lm): c = 0 reproduces plain 1PA, each coefficient changes the template |

## Setup

| item | value |
|---|---|
| SuperKludge_r | branch `1PA_rel_4` (from `rel_4`); `few/trajectory/ode/flux.py` changed, not committed |
| deviation | `X += eta * X_1PA(p, e) * c_X * v`, X = pdot, edot, Omega_phi, Omega_r, v = p^-1/2, X_1PA = eta * pdot1PA(a, p, e, chi2) etc. (the term evolve_1PA adds). It replaces the 0PA-relative form; slots unchanged: additional_args = [chi2, 1PA, primary, 2PA, deviation_included, c_p, c_e, c_Omphi, c_Omr] |
| signal | SuperKludge flags (1PA, primary, 2PA) = (1, 0, 1), no deviation, at the SK_files IMRI grid injection (p0 from the 2PA plunge, T 1 yr) |
| template | (1, 0, 0), deviation off (`1pa` fit) or on |
| compared | Phi_phi, Phi_r at 400 times up to 99% of the signal span, unweighted least squares (as EMRI_v_3) |
| free | m1, m2, a, p0, e0, Phi_phi0, Phi_r0, **chi2** (user, 2026-11-30) + the four coefficients |
| fits per point | `1pa` (no deviation, from the injection) -> `at_injection` (coefficients only, from the rate fit of the 2PA correction along the signal track) -> `free` (all, from at_injection) |

## Files

| file | role |
|---|---|
| `phase_fit.py` | the three fits at one point -> `results/phase_fit_IMRI_idx{p}.json`, log `logs/phase_fit_IMRI_idx{p}.log` |
| `batch_phase_fit.sh` | all 25 points in parallel on one node |
| `config.py`, `_setup.py`, `run_lm.py`, `check_model.py` | GPU LM settings and entry points of `../rel5_lm` |
| `make_seeds.py` | LM start: the injection, c = 0 |
| `make_baseline.py` | the 1PA floor and reference (GPU) |
| `batch_check.sh`, `batch_lm.sh` | check + baseline; LM, five points per job |
| `make_baseline_fisher.py`, `batch_fisher.sh` | 1PA reference Fisher; then fisher_at_best + summary (GPU job) |
| `fisher_at_best.py`, `make_summary.py`, `make_plots.py` | entry points of `../rel5_lm` |
| `make_lm_table.py` | copy-ready table of the GPU LM fits: best arm, 1 - O against the 1PA floor, r vs the SK 1PA fit, coefficients |
| `compare_r.py` | r = |b_1PA| / |b_dev| per parameter, against the CPU 1pa fit and the SK_files GPU LM 1PA fit |

## Checks

- flux.py change (2026-11-30, CPU, a = 0.5, p = 12, e = 0.3, chi2 = 0.95): deviation on with c = 0 reproduces the 1PA
  rhs exactly; with c = (3, -2, 1.5, 0.7) the added term equals eta X_1PA c_X v to a relative 1e-10 in all four rates.
- Smoke test of `phase_fit.py` at idx0 / idx4: plain 1PA at the injection ends 0.29 / 0.049 rad behind in Phi_phi;
  the rate-fit seed alone lowers the rms dPhi_phi 0.080 -> 0.019 / 0.0089 -> 0.0026. One template trajectory 0.1-0.2 s.

## Runs

| job | what | status |
|---|---|---|
| 742150 | `pf_1pa_rel4`, CPU-only request | cancelled 2026-11-30: hopper turned it into 36 cores + 3 GPUs and it waited for GPUs |
| 742217 | `pf_1pa_rel4`, 1-GPU allocation (GPU unused), all 25 points: 1pa, at_injection, free | done 2026-11-30, exit 0, 2.5 min. **free fits not converged**: at 22/25 points the free fit ends with a larger rms dPhi than the nested 1pa fit (e.g. idx3 8.0e-6 vs 3.2e-7); every fit stopped on `xtol` after ~20 evaluations. r tables (`compare_r.py`) not usable until re-run |
| 742247 | `r4_1pa_check`: check_model.py + make_baseline.py | done 2026-11-30, exit 0: all checks PASS (c = 0 gives plain 1PA exactly; each slot changes h). SK 1PA fits re-scored: rho_s = 20.0000, overlaps match the stored ones (1 - O from 7.8e-12 at idx14 to 3.2e-6 at idx2) |
| 742248-742252 | `r4_1pa_a`-`e`, GPU LM from the injection, c = 0, idx0-4 / 5-9 / 10-14 / 15-19 / 20-24, afterok 742247 | running 2026-11-30. Caveat: OVERLAP_TARGET 1 - 1e-10 (as rel_4) is looser than the 1PA floor at idx3, 4, 8, 9, 13, 14, 18, 19, 24, so those climbs may stop before beating plain 1PA; kept as is (user, 2026-11-30) |
| 742248 (a) | idx0-4 | done 2026-11-30, exit 0, 3h15m. Only idx2 beats the 1PA floor (1 - O 6.9e-10 vs 3.2e-6). idx0, 1, 3, 4 end below it after full and ladder (best 1 - O 3.1e-8 / 1.7e-9 / 2.2e-10 / 1.3e-10 vs 3.7e-10 / 1.1e-10 / 1.6e-11 / 9.2e-12): failed climbs, mostly `lambda_exhausted`, so their r is not a converged result |
| 742249 (b) | idx5-9 | done 2026-11-30, exit 0, 4h05m. idx5, 6, 7 beat the 1PA floor; idx8, 9 end below it |
| 742566 | `r4_1pa_f1`, from_1pa arm at idx0, 1, 3, 4, 8, 9 | done 2026-12-01, exit 0, 20 min. All end at the floor (gain 1.00-1.01). idx3, 4, 8, 9 stop at iteration 1 on `overlap_target`: the 1PA start already has 1 - O < 1e-10, so no climb happens and c = 0 exactly. idx0, 1 move to c ~ 1e-5 or below and stop on `lambda_exhausted` |
| 742842 | `r4_1pa_f2`, from_1pa arm at idx10, 11, 13, 18 (full and ladder both below the floor) | done 2026-12-01, exit 0, 18 min. As f1: idx13, 18 stop at once on `overlap_target` (c = 0); idx10, 11 end at c ~ 1e-5 or below, gain 1.00-1.01 |
| 742250-742252 (c, d, e) | idx10-14 / 15-19 / 20-24 | done 2026-12-01, exit 0, 4h45m / 4h03m / 2h20m. idx14, 19, 21, 24 end below the floor after full and ladder |
| 743294 | `r4_1pa_f3`, from_1pa arm at idx14, 19, 21, 24 | done 2026-12-01, exit 0, 13 min. All four stop at once on `overlap_target` with c = 0: plain 1PA |
| 743299 | `r4_1pa_cpu`, from_cpu arm at idx0, 1, 3, 4, 8, 9, 10, 11, 13, 18 | done 2026-12-01, exit 0, 1h32m. Starts at 1 - O 8e-9 to 3e-6; climbs 5-27 iterations, 9 stop on `lambda_exhausted`, 1 on `rel_tol`. All 10 end below the 1PA floor (1 - O 2.1e-10 to 3.4e-9 vs floors 9e-12 to 4.8e-10), with c of order 1-20 (e.g. idx3 (4.0, -16.8, 4.4, 4.9)). No improvement on from_1pa |
| 743667 | `r4_1pa_fisher`: make_baseline_fisher.py, fisher_at_best.py --case free, make_summary.py, all 25 points | done 2026-12-01: 25/25 reference and deviation Fishers, no FAIL; the reference re-scores every baseline overlap exactly. Then `make_plots.py` -> `plots/` (CPU). The SK 1PA fits held qS and phiS at the injection, so `config.R_EXCLUDE` leaves them out of the per-parameter r and r_geo (8 parameters); sigma, critical SNR and r_F keep all 10 |
