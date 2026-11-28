# prior_2 — as `../prior`, but the nD test asks for a critical SNR of 35 at 99% CL

Everything as in `../prior/README.md` (prior N(c_fit, (d σ_c)²) on c_p, c_e, c_Omphi, c_Omr, σ_c = marginal Fisher σ
without prior, one shared d, refit Fishers, 1D test max |b|/σ ≤ 2 over the 9 physical parameters, d_min = smallest
passing d, smooth fit of log10 d_min(a, e0) without idx4), except the nD test:

    nD:  ρ_crit(99%) = 20 D_CL / D ≥ 35,   D² = bᵀΣ⁻¹b over m1, m2, a, p0, e0,  D_CL² = χ²₅(0.99)
         i.e.  D² ≤ χ²₅(0.99) (20/35)² = 4.93

This is the 99% nD ρ_crit of the `EMRI_rel_4/plots` and `../prior/plots_prior_dmin` maps (`../prior` gave 16–18 at 90% there).

| code | output |
|---|---|
| `prior_scan.py` | `results/prior_dmin.md`, `results/prior_dmin.json`, `plots/prior_{curves,dmin,dmin_grid,shrink}.png`, log `logs/prior_scan.log` |
| `make_prior_plots.py` | `results/fisher_at_best_prior2_dmin/` (refit + prior at d_min, both), `plots_prior2_dmin/bias_1D/` (violins), `plots_prior2_dmin/critical_snr/`, log `logs/make_prior_plots.log` |

Run (login node, ~1 min each):  `python prior_scan.py && python make_prior_plots.py`

## Result (2026-11-26, target 35 at 99% CL)

History: target 40 at 90% (reachable at 19/25), then 35 at 90% (21/25), now 35 at 99% on request (CL in
`prior_scan.py`: `CL`, `RHO_TARGET`). The 99% ρ_crit is 1.28× the 90% one for the same D.

* **ρ_crit(99%) = 35 is reached at 22/25 points** (exactly 35 at d_min). Not reachable with any prior at 3, all
  a = +0.9, e0 ≥ 0.3: idx14 34.97 (just short), idx19 31.6, idx24 26.8 (no-prior values). These get no prior.
* d_min (both = nD), e0 rows 0.1 … 0.5:

  | a | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
  |---|---|---|---|---|---|
  | −0.9 | 0.00063 | 0.0014 | 0.0018 | 0.00084 | 0.00057 |
  | −0.5 | 0.00045 | 0.0011 | 0.0011 | 0.00055 | 0.0012 |
  | 0 | 0.0087 | 0.014 | 0.015 | 0.0085 | 0.0041 |
  | +0.5 | 0.027 | 0.038 | 0.031 | 0.023 | 0.014 |
  | +0.9 | 0.014 (idx4, failed climb) | 0.23 | none | none | none |

  The 1D test is unchanged (same as `../prior`).
* σ_prior in c units: a ≤ −0.5: c_p, c_e 7.5–28, c_Omphi, c_Omr 1.5–7; a = 0: 87–260, 11–28; a = +0.5: 210–470,
  25–59; idx9: 180–370, 68–89.
* σ shrink at d_min: m1, m2, a, p0 0.0008–0.043 at a ≤ −0.5, 0.008–0.024 at a = 0, 0.014–0.034 at a = +0.5,
  0.17–0.27 at idx9; e0 0.02–0.15 (0.24 at idx9).
* Fit (both = nD, 21 points): log10 d_min = −2.13 + 1.295 a − 0.0995 y + 0.376 a² − 0.1251 a y − 0.2848 y²,
  y = (e0 − 0.3)/0.2; RMS 0.21 dex, leave-one-out 0.27 dex. At a = +0.9 it rests on idx9 alone: do not use it there.
* Same caveats as `../prior`: prior centred on the fit (data used twice), d_min sits exactly on the limit, no margin.

Violins zoomed per spin group (one panel per a, own y range, ±4σ of every half-violin and both biases):
`plots_*dmin/bias_1D/violin_grid.png` and `per_param/violin_{param}.png` (replacing the shared-y-axis versions), drawn by `../violin_spin.py` from `make_prior_plots.py`.
