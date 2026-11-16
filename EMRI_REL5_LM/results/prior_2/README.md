# prior_2 — calibration test: Gaussian prior centred on the CPU *at-injection* coefficients

EMRI grid, 1PA signal, 0PA + REL5_1 template (14 parameters), T = 2.5 yr, 2nd-generation TDI AE, SNR 20.
Run 2026-11-15/16, GPU jobs 718497–718500, all 25 points. Code: `run_lm.py --arm prior_2`, `batch_prior.sh`
(`ARM=prior_2`), settings in `config.py` (PRIOR_* of "prior_2"); the run used the per-folder code that `rel5_lm`
replaced (same maths, outputs identical).

**This is not an analysis one could run on data.** The centre comes from a CPU phase fit with the physical
parameters held at the injection, so it carries knowledge of the true source. Read prior_2 as an injection-informed
upper bound on what a coefficient prior can do.

## What

    objective   Q = chi2 + (c - mu)^T F (c - mu)
    start       the free LM fit (best of results/full, results/ladder)
    centre mu   the CPU at-injection coefficients (EMRI_v_3/results/phase_fit_EMRI_idx{p}_REL5_1.json, "at_injection";
                these are also the free LM seeds, results/seeds.json)
    F           Sigma_cc^-1 / k^2,  k = 0.3   ("all5": width 0.3 data sigma in every coefficient direction)
                Sigma_cc from the data Fisher at the start; built once and held fixed

The setting was the best uniform one of a linear scan around the free fits (~200 settings per point; RESULTS.md §4.4),
which predicted all five r ≥ 1 at 19/25 points.

## Result (r = |b_0PA| / |b|, r > 1 better than 0PA; per point: `../../plots/tables/prior_arms.md`)

* Every point stays above the 0PA overlap; idx21 only through the T ladder (`../prior_2_ladder/`, 1 − O 2.0e-5 vs
  0PA 4.8e-5). 1 − O is 1.1e-6 … 4.3e-4 (free fits: median 1.8e-8).
* All five r ≥ 1 at **11/25** (free 7, combined 15); the linear prediction (19) was not reached, mostly through m2.

| | free | combined | prior_2 |
|---|---|---|---|
| median r m1 / m2 / a / p0 / e0 | 9.6 / 0.28 / 7.1 / 12.7 / 1.26 | 10.2 / 1.83 / 7.1 / 16.1 / 2.94 | 17.9 / 1.51 / 13.7 / 18.2 / 4.22 |
| r ≥ 1 count m1 / m2 / a / p0 / e0 | 24 / 10 / 21 / 23 / 18 | 25 / 18 / 22 / 24 / 22 | 22 / 15 / 23 / 24 / 22 |
| all five r ≥ 1 | 7/25 | 15/25 | 11/25 |
| median worst r | 0.25 | 1.52 | 0.93 |

* prior_2 passes where combined fails: idx1, 8, 11, 14 (idx14 includes the a = +0.9 spin, r 1.12).
* combined passes where prior_2 fails: idx2, 3, 7, 10, 13, 18, 23, 24 (mostly m2; idx13 m1, idx24 m1 and p0).
* Still failing in both: idx0, 5, 15, 21 (a ≤ −0.5, m2 / e0) and the a = +0.9 spin at idx4 (0.23) and idx9 (0.58).

Fisher (job 719304, data + prior F, `../fisher_at_best_prior_2/`, `../summary_prior_2.md`): median σ/σ_0PA m1 / m2 / a / p0 / e0 17.5 / 127 / 12.1 / 21.1 / 7.8 (free 86 / 505 / 59 / 102 / 42); the prior shrinks σ to ~0.26 of the data-only σ. ρ_crit nD 90 %: median 1260, min 67.5 (free 1020, 68); 1D 90 %: median 3100, min 169; max 1D |b|/σ median 0.011, max 0.20. Plots: `../../plots_prior_2/`, comparison with free and combined: `../../plots_compare/`.
