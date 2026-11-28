# EMRI_rel_4_analysis — how stable the REL4_1 Fishers are

The 13-parameter Fisher of `EMRI_rel_4` (9 physical + c_p, c_e, c_Omphi, c_Omr) has cond ~1e12–1e13; two runs at
the same point that differ by ~1e-7 gave intrinsic σ up to 2.6× apart (fisher_at_best vs fisher_at_best_refit).
This folder repeats the SK_files shift test (`SK_files/data/fishers/fisher_grid_optimized_shifts_*.py`) at the
REL4_1 best fits, to see how much σ, bias/σ and ρ_crit move.

| item | value |
|---|---|
| points | the 25 free fits of `EMRI_rel_4` (case `free`, `results/full`) |
| shifts | a + da, e0 + de, da ∈ (−0.005, 0, +0.005), de ∈ (−0.002, 0, +0.002); shift s = 3 i_a + i_e, shift 4 = the best fit (recomputed) |
| Fisher | as `rel5_lm/fisher_at_best.py`: SEF stable, DER_ORDER 6, Ndelta 12, step search at every shift, signal SNR 20, T 2.5 yr; no doubled-step repeat |
| differences from SK_files | 13 parameters (SK_files: 7 intrinsic); DER_ORDER 6 (SK_files 4); no per-shift distance rescaling to SNR 20 (template SNR stored as rho_h) |
| bias | the unshifted best-fit bias at every shift (as SK_files) |
| code | `shifted_fishers.py` (GPU, `batch_shifts.sh`), `analyse_shifts.py` (login node) -> `results/stability.md`, `stability.json` |
| prior | `prior/` (2026-11-26): tightest Gaussian prior on c_p, c_e, c_Omphi, c_Omr (centred on the fit, σ = d · marginal σ_c) that keeps the injection inside the 2σ / 90% region — see `prior/README.md` |
| prior_2 | `prior_2/` (2026-11-26): the same with the nD test set to ρ_crit(99%, m1, m2, a, p0, e0) ≥ 35 — see `prior_2/README.md` |
| prior_3 | `prior_3/` (2026-11-26): prior on the two c-directions that shrink m1, m2, a, p0, e0 most, nD ρ_crit(99%) ≥ 25, smooth-fit d where no d_min — see `prior_3/README.md` |
| config | `EMRI_rel_4/config.py` (this folder has none); SuperKludge_r must be on `rel_4` |

## Runs

| job | what | result |
|---|---|---|
| 725385–725389 (rel4_shift_a … e) | `shifted_fishers.py`, points 0–4, 5–9, 10–14, 15–19, 20–24, 9 shifts each -> `results/shift_{s}/`, logs `logs/shifts_idx*.log` | done 2026-11-20: 225/225 positive definite. σ max/min over the 9 shifts, median over points: m1 2.5, m2 2.1, a 2.2, p0 2.1, e0 1.9, extrinsic 1.05–1.24; outliers 9–25× at idx1, 13, 16, 17, 22. ρ_crit max/min median 1.2 (1.1–1.7), shift median = best-fit ρ_crit (0.94–1.00). Shift-median σ = 0.98× the refit σ, 2.0–2.3× the free (pre-fix) σ; shift 4 repeats the refit σ (median 1.00; 8 points off by 10–50%, idx16 m1 5×). Median max 1D bias/σ 0.004 |
| — (login node, 2026-11-22) | `flux_terms.py`, all 25 points: rates pdot, edot, Ω_φ, Ω_r (per s) along the 1PA injected trajectory (0PA + 1PA term) and the 0PA + REL4_1 best-fit trajectory (0PA + deviation term), from SuperKludgeFlux on/off at the same (p, e) -> `plots/flux_terms_idx*.png`, `results/flux_terms/flux_idx*.npz`, log `logs/flux_terms.log` | implied c_X(t) = ((X_0PA+X_1PA)_inj − X_0PA,best)/(η_best X_0PA,best v_best), same t -> `results/flux_terms/implied_coeffs.md`, `plots/implied_coeffs.png`. c_Omphi, c_Omr: implied = fit (flat in t, to < 1%; except idx4, where the fit is ≈ 0 and the implied value swings around it); c_p: implied within ~12% of the fit, 27–33% above it at a = +0.9 (e0 ≥ 0.2), 32% below at idx4; c_e: close at e0 ≥ 0.3, scattered at e0 ≤ 0.2. All points and t: c_p 6–222, c_e −75–294, c_Omphi −0.09–71, c_Omr −1.3–83. Injection only (X_1PA/(η X_0PA v), no fit): c_p −0.5–5.9, c_e −0.4–19, c_Omphi 0.3–4.5, c_Omr 0.3–8.1, so most of the fitted c compensates the best fit's own 0PA shift (m1, m2, a, p0, e0), not the 1PA term alone |
