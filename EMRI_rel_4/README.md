# EMRI_rel_4 — 1PA signal vs 0PA + REL4_1 deviation, free LM fits

REL4_1 is REL5_1 without K: one coefficient per rate, no shared v^4 term.

    X += eta · X_0PA(p, e) · c_X v,     v = p^-1/2,   X = pdot, edot, Omega_phi, Omega_r

Everything else (data, TDI, LM controls, seeds, free arm) is as in `EMRI_REL5_LM`; the code is the shared package
`../rel5_lm`, the settings are in `config.py`.

| item | value |
|---|---|
| deviation | SuperKludge_r @ **rel_4**, `few/trajectory/ode/flux.py`; additional_args `[chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included, c_p, c_e, c_Omphi, c_Omr]` |
| fitted (13) | m1, m2, a, p0, e0, qS, phiS, Phi_phi0, Phi_r0 + c_p, c_e, c_Omphi, c_Omr |
| start | injected parameters + the coefficients fitted to the 1PA phases at the injection (`make_seeds.py`, form REL4_1 of `EMRI_v_3`) -> `results/seeds.json` |
| arms | `full` at T = 2.5 yr; `ladder` only if `full` ends below the 0PA overlap. No prior arm. |

## Runs

| job | what | result |
|---|---|---|
| 720974 (EMRI_v_3) | CPU phase fit, REL4_1, 25 points | all five r >= 1 at 4/25 (GPU 0PA reference), REL5_1 12/25; m2 and e0 fail, a = +0.9 phases 10–50× worse than REL5_1 |
| – (login node) | `make_seeds.py`, 25 points | done; idx0 equals the EMRI_v_3 at-injection fit to 1e-4 (flux.py on rel_4 = the CPU form) |
| 721005 (rel4_check) | `check_model.py` | passed: GR limit exact, all four slots active |
| 721011–721015 (rel4_a … rel4_e) | LM, `full` arm, points 0–4, 5–9, 10–14, 15–19, 20–24 | done, all 25 above the 0PA overlap (no ladder) |
| 721368 (rel4_fisher) | 13-parameter Fisher at the 25 free fits + `make_summary.py` | done; **made with the m2 bug below** |
| 724514–724518 (rel4_rf_a … e) | `run_lm.py --arm refit` (`ARM=refit batch_lm.sh`): one more climb from each free fit with the fixed StableEMRIFisher -> `results/refit/`, logs `logs/lm_refit_idx{p}.log` | done: no fit moved (overlap and biases equal to the free fits to the printed digits; 0–1 accepted steps, lambda exhausted) — the m2 bug changed the LM path, not the χ² minimum |
| 724519 (rel4_fish_rf) | Fisher at the refit fits (`CASE=refit`) -> `results/fisher_at_best_refit/`, `results/summary_refit.md`; held until the five refit jobs end OK | done (2 h 44 min): intrinsic σ ~2× larger (median σ_new/σ_old m1 2.03, m2 2.09, a 2.08, p0 2.08, e0 1.66; extrinsic unchanged), nD D and ρ_crit unchanged (median ratio 1.000), max 1D bias/σ ~0.6× |

**StableEMRIFisher m2 bug (2026-11-19).** In `StableEMRIDerivative` the derivative with respect to m1, m2 added
`wave_amps / mu * dmu_dm` for the mass dependence of the distance scaling, but each stencil step's amplitudes are
already divided by that step's own `dist_dimensionless`, so it was counted twice: ∂h/∂m2 had a spurious + h/m2
(claimed at the time: Γ_m2m2 about 1.9× too large — wrong, see the correction below). Fixed upstream in commit 8a4e992 (branches `few2.2update`,
`refactor`, which need few 2.2.1 and a changed API, so not usable here); the same lines were removed by hand on
`docs_install_tests` (working tree, not committed). The LM Jacobian uses these derivatives too, hence the refit.
The 0PA / PN reference fits and Fishers (`EMRI_1PA_PN_DEV`) and the REL5_1 runs were made with the bug and are
not redone.

**CORRECTION (2026-11-20, revised after EMRI_rel_4_analysis).** For the 0PA and PN Fishers (9, 11 parameters) the fix changes nothing (σ within 1.7%, job 725301; the PARIS posteriors agree with them to 1–5%): the term is ~1e-7 of Γ. For the 13-parameter REL4_1 Fisher it does matter, because the term is an amplitude-only direction that breaks the near-degeneracy of m1, m2, a, p0 with the coefficients: with the fix, σ of m1, m2, a, p0 is ~2× larger at a ≤ +0.5 (≈1× at a = +0.9). This is systematic, not noise: the shift-4 repeat (EMRI_rel_4_analysis) reproduces the refit σ, median ratio 1.00 (17/25 points within 10%, idx16 up to 5×), and the median over the 9 shifted Fishers is 0.98× the refit σ. Use fisher_at_best_refit. D and ρ_crit are the same in all runs (shift spread max/min median 1.2).**

## Results (free fits)

r = \|b_0PA\| / \|b_REL4_1\| against the 0PA LM fits of `EMRI_1PA_PN_DEV`. All five intrinsic r >= 1 at **2/25**
(idx17, 22); REL5_1 (`EMRI_REL5_LM`, same seeds and arm) 7/25.

* m2 fails at 21/25 points.
* a = +0.9: all five points fail, r down to 0.01 in m1 and p0; 1 − O from 1e-6 to 1.4e-4 (idx4), against ~1e-7 for REL5_1.
* The coefficients are smooth over the grid, c_Omphi ≈ c_Omr everywhere, and all four grow with spin (the
  frequency coefficients ~3–10 at a ≤ −0.5, ~21–28 at a = 0, ~38–46 at a = +0.5, ~64–82 at a = +0.9): without K
  they carry the spin dependence. idx4 is a failed climb (c_e 203, the frequency coefficients ~0).

**Do not touch `flux.py` or switch SuperKludge_r off `rel_4`** while these jobs run.
