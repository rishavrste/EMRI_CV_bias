# prior — Gaussian prior on the REL4_1 coefficients, from the Fishers only

Goal: shrink the physical-parameter σ that the four deviation coefficients inflate, while the injection still lies
inside the posterior credible region. No new waveforms; everything is Fisher algebra on the login node.

| item | choice |
|---|---|
| prior | one 1D Gaussian per coefficient c_p, c_e, c_Omphi, c_Omr, **centred on the best-fit c** (MAP does not move) |
| width | σ_prior,X = d · σ_X, σ_X = marginal Fisher σ of c_X without prior (√(Γ⁻¹)_XX); **one shared d** |
| posterior | Γ + diag(1/σ_prior²) on the c block; Σ(d) = its inverse, 9 physical parameters |
| bias | b = best fit − injection (fixed, since the prior is centred on the fit) |
| tests | 1D: max_i \|b_i\|/σ_i ≤ 2 (2σ); nD: D² = bᵀΣ⁻¹b ≤ χ²₉(90%) = 14.68; both over m1, m2, a, p0, e0, qS, phiS, Phi_phi0, Phi_r0 |
| d_min | smallest d passing the test (log scan 1e-8 … 1e4, bisection), for 1D, nD and both; "c fixed ok" = passes at d → 0 |
| interpolation | smooth polynomial fit of log10 d_min(a, e0), degree by leave-one-out RMS; idx4 (failed climb) left out |
| Fisher | `EMRI_rel_4/results/fisher_at_best_refit` (all 25 points) |
| code | `prior_scan.py` -> `results/prior_dmin.md`, `results/prior_dmin.json`, `plots/prior_{curves,dmin,shrink}.png`, log `logs/prior_scan.log` |

Run (login node, ~1 min):  `python prior_scan.py`

## Result (2026-11-26)

* **The nD test sets d_min everywhere.** With c fixed, D² jumps to 1e3–1e8 at every point: the bias lies along the
  m1–m2–p0–c degeneracy that a tight prior closes. The 1D 2σ test alone passes even with c fixed at 18/25 points
  (all a ≤ 0, and a = +0.5 at e0 = 0.4, 0.5, and idx4); it binds only at a = +0.5 (e0 ≤ 0.3) and a = +0.9.
* d_min (both) grows with spin: **a = −0.9, −0.5: 2.5e-4 – 1.0e-3**; a = 0: 2.2e-3 – 8.1e-3; a = +0.5: 6.0e-3 –
  2.0e-2; a = +0.9: 0.12 – 0.31 (idx4 8.2e-3, excluded). Weak e0 dependence.
* In c units at d_min (σ_c = 114–32359): a ≤ −0.5: σ_prior ≈ 4–16 (c_p, c_e), 0.8–4 (c_Omphi, c_Omr); a = 0: 48–140,
  6–16; a = +0.5: 100–250, 13–28; a = +0.9: 90–390, 34–77.
* σ shrink at d_min, σ(d_min)/σ(no prior): m1, m2, a, p0 ≈ 0.001–0.04 at a ≤ +0.5 (25–1000× tighter), e0 0.01–0.15;
  a = +0.9 only 0.09–0.27; extrinsic 0.58–0.98.
* Fit (both = nD): log10 d_min = −2.449 + 1.393 a − 0.0569 y + 0.5948 a² − 0.0317 a y − 0.2544 y², y = (e0 − 0.3)/0.2;
  RMS 0.23 dex, leave-one-out 0.30 dex (factor ~2). The 1D fit (7 finite points) is valid only for a ∈ [+0.5, +0.9].
* At d_min the nD test sits exactly on its limit, and the Fisher itself moves 1.2–2.5× under small shifts
  (`../results/stability.md`), so d_min carries no margin.

## Violin and critical-SNR plots (2026-11-26)

`make_prior_plots.py` writes refit Fisher + d_min prior (test "both") per point to
`results/fisher_at_best_prior_dmin/` and runs the shared `rel5_lm/plots` violins and critical_snr on it (EMRI_rel_4
config, outputs redirected here) -> `plots_prior_dmin/bias_1D/`, `plots_prior_dmin/critical_snr/`, log
`logs/make_prior_plots.log`. These plots use the intrinsic five (m1, m2, a, p0, e0; χ²₅), as in `EMRI_rel_4/plots`.

* nD ρ_crit (90%) with the prior: 15.9–18.4 at all 25 points (0PA 0.45–2.1, PN 4.2–39.7), 8.5–35× the 0PA value.
  Nearly flat **by construction**: d_min puts the 9-parameter D² on its 90% limit at SNR 20, so the 5-parameter
  ρ_crit lands just below 20. Against PN: 1.1–3.8× better except a = +0.5, +0.9 at e0 ≤ 0.2 (0.46–0.87×).
* 1D ρ_crit (90%) with the prior: 41–663 at a ≤ +0.5, 21–45 at a = +0.9.

Violins zoomed per spin group (one panel per a, own y range, ±4σ of every half-violin and both biases):
`plots_*dmin/bias_1D/violin_grid.png` and `per_param/violin_{param}.png` (replacing the shared-y-axis versions), drawn by `../violin_spin.py` from `make_prior_plots.py`.
