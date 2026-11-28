# prior_3 — prior on two directions of the four coefficients only

As `../prior_2` (refit Fishers, prior centred on the fit, d_min scan, smooth fit of log10 d_min(a, e0) without idx4,
violins with one y range per spin, critical-SNR maps), except:

| item | prior_3 |
|---|---|
| directions | per point, from the no-prior covariance Σ = Γ⁻¹: fixing u = v·c lowers each σ_i² (i = m1, m2, a, p0, e0) by the fraction corr(u, θ_i)²; v_1, v_2 = the two directions with the largest summed drop g = Σ_i corr(u, θ_i)² (max 5), from the generalised eigenproblem Σ_cS W Σ_Sc v = g Σ_cc v, W = diag(1/σ_i²); u_1, u_2 are uncorrelated |
| prior | one 1D Gaussian per u_k, centred on the fit, σ_prior,k = d · σ_u,k (σ_u,k = marginal σ of u_k), one shared d; prior Fisher Σ_k v_k v_kᵀ/σ_prior,k² on the c block; the other two c directions free. Posterior = exact rank-2 (Woodbury) update of Σ |
| tests | 1D max \|b\|/σ ≤ 2 (9 physical); nD ρ_crit(99%) ≥ **25** (m1, m2, a, p0, e0; D² ≤ χ²₅(0.99)(20/25)² = 9.66) |
| d used | d_min (both) where finite; elsewhere ("u fixed ok") the smooth fit of log10 d_min, extrapolated |

| code | output |
|---|---|
| `prior_scan.py` | `results/prior_dmin.md` (v_1, v_2, σ_u, g, d used), `results/prior_dmin.json`, `plots/prior_{curves,dmin,dmin_grid,shrink}.png` (grid 4th panel: d used and its ρ_crit), log `logs/prior_scan.log` |
| `make_prior_plots.py` | `results/fisher_at_best_prior3_dmin/`, `plots_prior3_dmin/bias_1D/` (violins, one y range per spin), `plots_prior3_dmin/critical_snr/`, log `logs/make_prior_plots.log` |

Run (login node, ~1 min each):  `python prior_scan.py && python make_prior_plots.py`

History (all replaced): one direction = largest-variance eigenvector of Σ_cc, ρ_crit(99%) ≥ 40 (σ of m1, m2, a, p0
shrank only to 0.6–0.95 at several a < 0 points); one direction = top 5D canonical correlation (meaningless: every c
direction has canonical correlation ≈ 1 with the intrinsic set, ρ² came out > 1); two directions at ρ_crit ≥ 40
(scan only); now two directions at ρ_crit(99%) ≥ 25.

## Result (2026-11-26)

* g_1 = 4.3–4.99 at all points except idx20 (3.7): one direction already removes ~95% of each intrinsic σ²; g_2 =
  0.006–1.25. Both directions lie mostly in the c_Omphi–c_Omr plane (v ≈ (−0.1, 0.05, 0.75, −0.66) and a second
  combination of the two frequency coefficients); c_p, c_e enter only at a = −0.9 (idx5, idx20) and idx22, idx24.
* **ρ_crit(99%) ≥ 25 is met at all 25 points.** d_min (= nD, both) at 14 points: a = 0: 0.00019–0.00077; a = +0.5:
  0.00069 (idx8) – 0.039; a = +0.9: 0.074–0.35; idx11 0.00012. The other 11 (all a = −0.9, idx1, 6, 16, 21, idx3, idx4)
  pass even with u_1, u_2 fixed; they get the fit d (1e-6 – 0.04) and keep ρ_crit 27.5–71.
* Fit (14 points, degree 1, valid a ∈ [−0.5, +0.9], extrapolated to a = −0.9): log10 d = −3.229 + 2.539 a + 0.4284 y,
  y = (e0 − 0.3)/0.2; RMS 0.40 dex, leave-one-out 0.53 dex (factor ~3).
* σ shrink at the d used, m1, m2, a, p0, e0: 0.003–0.15 at a ≤ +0.5 (similar to prior_2), 0.075–0.11 (idx9),
  0.16–0.34 (idx14, 19, 24). 1D max b/σ ≤ 0.85 everywhere except idx9 (1.78, still ≤ 2).
* Same caveats as before: prior centred on the fit (data used twice), d_min on the limit (no margin).
