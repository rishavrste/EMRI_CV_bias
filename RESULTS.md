# Results

Status 2026-11-16. Numbers come from the folders named in each section; per-point tables are there.
Convention throughout: **r = |b_0PA| / |b_template|** per parameter, b = best fit − injection (phases wrapped);
**r > 1 means the template's best fit is closer to the injection than plain 0PA**. "All five" = m1, m2, a, p0, e0.

## 1. The question

A 0PA template fitted to a 1PA signal is biased. Extra deviation parameters always raise the overlap; the question is
whether they **absorb the 1PA physics** (physical parameters move back toward the injection, r > 1) or merely
**trade against the masses** (overlap up, bias the same or worse). The target is a deviation with ≲ 5 coefficients
giving r ≥ 1 in all five intrinsic parameters across the 25-point grid, including a = +0.9.

## 2. Before REL5_1 (summary; details in DEVIATION_PROBLEM.md §4 and the folder READMEs)

| deviation | where | outcome |
|---|---|---|
| PN: C_p, C_e (2.5PN-type pdot, edot) | `src/`, `EMRI_1PA_PN_DEV/` | the 0PA / PN reference; overlap up, bias reduced only partly |
| PN × (p/10)^n | `EMRI_1PA_PN_POWER_DEV/` | more freedom, no systematic bias reduction |
| PN + environmental power law | `EMRI_1PA_PN_ADD_DEV/` | as above |
| PN + C_p-driven frequency term | `EMRI_1PA_freq/`, `consistency_check/` | overlap improves, m1 bias gets *worse*: the term is not the 1PA shape |
| leading-shape families, SVD bases, other forms | `check_models/` | led to the 0PA-relative forms of `EMRI_v_3/` |

Key fact (DEVIATION_PROBLEM.md §3): the SuperKludge 1PA correction is close to the template's own 0PA rate times a
low-order polynomial in v = p^-1/2. That motivated the **REL5_1** form:

    X += eta · X_0PA(p, e) · (c_X v + K v^4),   X = pdot, edot, Omega_phi, Omega_r   (5 coefficients)

## 3. CPU proxy screens (`EMRI_v_3/`; phases only, no noise weighting — a ranking)

* REL5_1 is the best compact form tested. Alternatives (REL5_1S shifted forms, REL5_3, REL6, REL5_2v, REL8_1 with a
  v^4 slope per rate, REL5_4_new with separate flux / frequency v^4) either fit the phases better while moving the
  parameters more, or **do not fix the a = +0.9 spin bias** (REL8_1: residual 3–10× lower at a = +0.9, spin r still
  0.22–0.49).
* The CPU optimiser often stops at local minima (REL5_4_new, which contains REL5_1, ended worse at 8 IMRI points).
* A coefficient prior on the CPU fit helps only EMRI idx16; it does not touch the a = +0.9 spin (idx4) or p0 (idx19).

## 4. EMRI, 0PA + REL5_1 LM (`EMRI_REL5_LM/`)

### 4.1 Free fits (25 points)
* Every fit beats the 0PA overlap (gain 13× – 9e4×); against PN it is lower at 5 points with a ≤ −0.5.
* Bias: median r m1 9.6, m2 **0.28**, a 7.1, p0 12.7, e0 1.26; **all five r ≥ 1 at 7/25**. m2 is the parameter that
  gets worse (15 points): the LM coefficients drift to c_p ≈ +14…+29, a nearly flat direction (Δχ² ≤ 0.01 at SNR
  20) that trades against the mass ratio. At a = +0.9 the spin is worse (idx4 0.16, idx9 0.30, idx14 0.47).
* Cost: marginal σ grows 40–500× (median σ/σ_0PA m1 86, m2 505, a 59, p0 102, e0 42) because the coefficients are
  nearly degenerate (Fisher condition numbers 1e10–1e13). ρ_crit nD 90 % rises to 68–2470 (0PA 0.5–2.1, PN 4–40),
  mostly from the σ growth, not the bias reduction.

### 4.2 Where the CPU fit is better: prior_1 (9 points)
The CPU free fits keep c_p ≈ 0 and have all five r ≥ 1 at **idx2, 3, 6, 7, 8, 10, 13, 17, 20** where the LM does not.
prior_1 re-climbs there with a Gaussian prior on the coefficients, centred on the CPU free-fit coefficients, width
k = 0.1 data σ in every coefficient direction ("all5"), started from the CPU fit:

| point | min r free | min r prior_1 | 1 − O prior_1 (0PA) |
|---|---|---|---|
| idx2 | 0.10 | 1.94 | 4.9e-6 (3.0e-5) |
| idx3 | 0.16 | 1.52 | 1.5e-6 (1.2e-4) |
| idx6 | 0.13 | 7.98 | 3.6e-6 (1.6e-5) |
| idx7 | 0.12 | 3.62 | 5.0e-6 (3.6e-5) |
| idx8 | 0.21 | 0.9994 (m2) | 1.2e-5 (2.2e-4) |
| idx10 | 0.23 | 2.01 | 1.2e-6 (1.8e-5) |
| idx13 | 0.28 | 2.17 | 2.7e-6 (2.4e-4) |
| idx17 | 0.30 | 2.44 | 1.4e-6 (3.8e-5) |
| idx20 | 0.48 | 2.10 | 2.4e-7 (5.3e-6) |

All stay above the 0PA overlap; the prior keeps c_p at −0.4 … +2.4. A linear scan predicted, and two cancelled GPU
runs confirmed (idx12: m2 r 1.55 → 0.49), that the same prior makes the points where the CPU fit is worse
(idx12, 16, 19, 24) worse — so prior_1 is used only at these 9.

### 4.3 Combined (prior_1 at the 9, free elsewhere) — `plots_combined/`, `plots_compare/`

| | free | combined |
|---|---|---|
| median r m1 / m2 / a / p0 / e0 | 9.6 / 0.28 / 7.1 / 12.7 / 1.26 | 10.2 / **1.83** / 7.1 / 16.1 / 2.94 |
| r ≥ 1 count m1 / m2 / a / p0 / e0 | 24 / 10 / 21 / 23 / 18 | 25 / 18 / 22 / 24 / 22 |
| **all five r ≥ 1** | 7/25 | **15/25** (16 with idx8) |
| median worst r | 0.25 | 1.52 |
| ρ_crit nD 90 %: median (min) | 1020 (68) | 811 (68) |
| median 1 − O | 1.8e-8 | 3.4e-7 |
| median σ/σ_0PA m1 / m2 / a / p0 / e0 | 86 / 505 / 59 / 102 / 42 | 33 / 168 / 20 / 26 / 13 |

Still failing (10): the a ≤ −0.5 points idx0, 1, 5, 11, 15, 21 (m2, sometimes e0; the CPU fit is bad there too)
and the a = +0.9 spin at idx4, 9, 14; idx8 at 0.9994.

### 4.4 Other prior settings (linear scan around the free fits; not yet run on the GPU except prior_2)
~200 settings per point (u1, w_X for each intrinsic X, pairs, triples, all5; k = 1 … 0.01; centre on the CPU free or
at-injection coefficients). all5 wins almost everywhere. One uniform setting over all 25 points:

| setting | all five r ≥ 1 | median worst r | still failing |
|---|---|---|---|
| all5, k = 0.1, CPU free-fit centre (= prior_1 everywhere) | 12/25 | 0.72 | 0, 1, 4, 5, 9, 11, 12, 14, 15, 16, 19, 21, 24 |
| **all5, k = 0.3, CPU at-injection centre** | **19/25** | **2.10** | 4, 9, 14, 15, 21, 24 |
| w_m1 … w_e0, k = 0.01, at-injection centre | 18/25 | 1.46 | 3, 4, 9, 10, 14, 21, 24 |

No prior on these coefficients fixes the a = +0.9 spin (best r: idx4 0.23, idx9 0.60, idx14 0.95).

### 4.5 prior_2 — calibration test (`results/prior_2/README.md`)
all5, k = 0.3, centred on the CPU **at-injection** coefficients (= the free LM seeds), started from the free LM fit,
all 25 points (jobs 718497–718500). **The centre comes from a fit with the physical parameters held at the
injection, so it carries knowledge of the true source: read prior_2 as an injection-informed upper bound, not an
analysis one could run on data.**

| | free | combined | prior_2 |
|---|---|---|---|
| median r m1 / m2 / a / p0 / e0 | 9.6 / 0.28 / 7.1 / 12.7 / 1.26 | 10.2 / 1.83 / 7.1 / 16.1 / 2.94 | 17.9 / 1.51 / 13.7 / 18.2 / 4.22 |
| all five r ≥ 1 | 7/25 | **15/25** | 11/25 |
| median worst r | 0.25 | 1.52 | 0.93 |

* All 25 stay above the 0PA overlap (idx21 only through the T ladder); 1 − O 1.1e-6 … 4.3e-4.
* The linear prediction (19/25) was not reached: the real climbs end farther from the linear point, mostly in m2.
* prior_2 fixes idx1, 8, 11, 14 (idx14 including the a = +0.9 spin, r 1.12) but loses m2 at most prior_1 points
  (idx2, 3, 7, 10, 13) and at idx18, 23, 24. Failing in every case: idx0, 5, 15, 21 and the spin at idx4 (0.23), idx9 (0.58).
* Even an injection-informed centre does not reach r ≥ 1 everywhere.
* Fisher (data + prior): median σ/σ_0PA m1 / m2 / a / p0 / e0 17.5 / 127 / 12.1 / 21.1 / 7.8; ρ_crit nD 90 % median 1260
  (min 67.5), about the free fits' (1020, 68): σ shrinks but so does the bias.

## 5. IMRI, 0PA + REL5_1 LM (`IMRI_REL5_LM/`)

| | free | prior (k = 1, u1) | prior_2 (k = 0.01, u1 + w_m2) |
|---|---|---|---|
| median r m1 / m2 / a / p0 / e0 | 1.86 / 0.68 / 1.79 / 1.94 / 1.28 | 2.20 / 0.41 / 1.60 / 1.41 / 1.44 | 1.77 / 1.17 / 6.44 / 2.84 / 1.09 |
| all five r ≥ 1 | 7/25 | 7/25 | 7/25 |
| ρ_crit nD 90 %: median (min) | 92 (19) | 92 (19) | 43 (9.1) |
| max 1D \|b\|/σ: median (max) | 0.05 (0.28) | 0.07 (0.31) | 0.51 (3.3) |

* The free fits need the T ladder at a = +0.9 to beat 0PA. prior (k = 1) changes almost nothing; prior_2 halves the
  median bias but shrinks σ 10–100×, so the remaining bias becomes significant: ρ_crit < 20 at idx4, 9, 11, 14, 19, 24.
* The a = +0.9 spin bias is untouched by any prior direction, as on the EMRI grid.

## 6. What is established, what is open

* REL5_1 absorbs most of the 1PA effect in m1, a, p0 (median r 7–13 EMRI) but its coefficients are nearly
  degenerate with the mass ratio: left free, the fit trades c_p against m2.
* Holding the coefficients near a physically motivated value (prior_1) fixes this wherever the CPU phase fit itself
  is unbiased: 15/25 EMRI points with all five r ≥ 1, overlap still better than 0PA everywhere.
* **Open:** (1) the a = +0.9 spin bias — no tested form or prior removes it; (2) EMRI a ≤ −0.5 m2, where the CPU fit
  is also biased; (3) a prior centre that does not use the injection (prior_2 is only a bound); (4) σ growth from
  the extra coefficients dominates the critical-SNR gain.

## 7. Checks and known issues (2026-11-15)

| item | status |
|---|---|
| job logs (EMRI_REL5_LM, IMRI_REL5_LM, EMRI_v_3) | no failures in the final logs |
| LM fits | all finished; none below the 0PA overlap except documented ones (EMRI reseed idx3; IMRI "full" at a = +0.9, superseded by the ladder) |
| Fishers | all positive definite, but near-singular (Jacobi-rescaled smallest eigenvalue 1e-13 … 1e-10) |
| IMRI signal SNR | 19.80–20.62 instead of 20 (SK_files distances); "SNR 20" numbers off by ≤ 3 %, same for 0PA, PN, REL5_1. Not corrected |
| EMRI `run_lm.py` | `reseed()` was defined twice and a section header duplicated (from porting the IMRI prior code); removed in `rel5_lm/run_lm.py` |
| plot convention | EMRI `fit/r_factor.png` and `overall_r` used the inverted r (REL5/0PA); regenerated with r = \|b_0PA\|/\|b\| |
| shared code | IMRI and EMRI outputs regenerated with `rel5_lm` (summaries, tables) are identical to the old ones; prior F and mu identical to the old code. GPU check (`check_model.py`) and the prior_2 Fisher ran with the shared code: check identical to the first one, overlaps at all 25 prior_2 fits identical to the LM runs |
