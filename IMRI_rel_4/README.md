# IMRI_rel_4 — 1PA signal vs 0PA + REL4_1 deviation, free LM fits (IMRI grid)

The IMRI counterpart of `../EMRI_rel_4` (user, 2026-11-28). REL4_1 is REL5_1 without K: one coefficient per rate.

    X += eta · X_0PA(p, e) · c_X v,     v = p^-1/2,   X = pdot, edot, Omega_phi, Omega_r

Everything except the grid is as `EMRI_rel_4`; the grid values (m1 1e6, m2 1e3, T 1 yr, ladder, 0PA / PN baseline)
are those of `IMRI_REL5_LM`. Code: the shared package `../rel5_lm`, settings in `config.py`.

| item | value |
|---|---|
| deviation | SuperKludge_r @ **rel_4**, `few/trajectory/ode/flux.py`; additional_args `[chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included, c_p, c_e, c_Omphi, c_Omr]` |
| fitted (13) | m1, m2, a, p0, e0, qS, phiS, Phi_phi0, Phi_r0 + c_p, c_e, c_Omphi, c_Omr |
| start | injected parameters + the coefficients fitted to the 1PA phases at the injection (`make_seeds.py`, form REL4_1 of `EMRI_v_3`) -> `results/seeds.json` |
| arms | `full` at T = 1 yr; `ladder` (0.95, 0.975, 0.99, 1.0 yr) only if `full` ends below the 0PA overlap. No prior arm |
| 0PA reference | `IMRI_REL5_LM/baseline` (best_fits.json, fisher_at_best) |

CPU phase fits of this form (`EMRI_v_3`, job 735746): all five intrinsic r ≥ 1 at 0/25 (REL5_1 15/25), m2 worse
than 0PA at every point. The GPU run is to check that on the full waveform.

## Runs

| job | what | result |
|---|---|---|
| — (login node) | `make_seeds.py`, 25 points -> `results/seeds.json`, `logs/make_seeds.log` | done 2026-11-28; equal to the EMRI_v_3 at-injection coefficients (c_p, c_Omphi, c_Omr to 1e-4, c_e to ≤ 3%) |
| 738677 (rel4i_check) | `check_model.py` (GR limit, all four slots reach flux.py) -> `logs/check_model.log` | passed (6/6) |
| 738721–738725 (rel4i_a … e) | LM, `full` arm then `ladder` if needed, points 0–4, 5–9, 10–14, 15–19, 20–24 -> `results/{full,ladder}/`, logs `logs/lm_idx{p}.log` | done 2026-11-29; all 25 finished (idx24 ladder O 0.99992) |
| 740374 (rel4i_fisher) | `fisher_at_best.py --case free` (13x13 Fisher at the best arm of each point), then `make_summary.py` -> `results/fisher_at_best/`, logs `logs/fisher_at_best.log`, `logs/make_summary.log` | done 2026-11-29; 25/25, all positive-definite after Jacobi rescaling (min eig 1e-13..6e-12, cond 2e12..8e13), doubled steps agree; summary `results/summary.md` |
| — (login node) | `make_plots.py` (fit, critical_snr, extra_dof, bias_1D, tables), then `EMRI_rel_4_analysis/violin_spin.py` with this config (per-spin y ranges, overwrites `bias_1D/violin_grid.png`, `per_param/`) -> `plots/`, logs `logs/make_plots.log`, `logs/violin_spin.log` | done 2026-11-29 |

**Do not switch SuperKludge_r off `rel_4`** while these jobs run.
