# EMRI_v_3 — quick CPU tests of deviation forms (trajectory phases only)

This folder is where new deviation forms are tried before any GPU run. It compares the orbital phases Φ_φ and
Φ_r of a template with the deviation against the SuperKludge 1PA signal. There is no waveform, no noise and no
Fisher here, so the numbers rank forms and give starting points; they are not biases. The GPU fits live in
`EMRI_REL5_LM`, `IMRI_REL5_LM` (REL5_1) and `EMRI_LEAD7_LM`, `IMRI_LEAD7_LM` (LEAD7_CO).

SuperKludge_r must be on branch `PN_v_3` or `LEAD7_CO` (checked at start). Nothing here edits flux.py: each form
is added by subclassing the flux class (`phase_fit_v3.slot_flux`), so the branch only matters for the 0PA rates.

The deviation forms learned from an SVD of the SK 1PA are in `../EMRI_SVD_RUN` (not used; see its README).

## The deviation forms (`forms_v3.py`)

Every form adds a term linear in its coefficients to the four rates X = pdot, edot, Ω_φ, Ω_r:

    X += eta · S_X(p, e) · Σ_k x_k g_kX(v),     v = p^-1/2,   eta = m1 m2 / (m1 + m2)^2

S_X is either the template's own 0PA rate (relative forms, "0pa") or the leading 1PA shape L_X ("lead"):

    L_pdot = (1−e²)^1.5 (8 + 7e²) / p^3.5         L_edot = e (1−e²)^1.5 (304 + 121e²) / p^4.5
    L_Ωφ = L_Ωr = (1−e²)^1.5 / p²

| form | n | added term | note |
|---|---|---|---|
| B | 4 | C_X | leading amplitudes only (reference) |
| V3 | 5 | C_X + K v³ | |
| REL5_0 | 5 | c_X + K v³ | relative |
| **REL5_1** | 5 | **c_X v + K v⁴** | relative; the GPU form of EMRI/IMRI_REL5_LM (flux.py on PN_v_3) |
| REL8_1 | 8 | c_X v + k_X v⁴ | one v⁴ slope per rate |
| REL5_1S, REL5_1S2 | 5 | c_X (v − v0) + K v⁴, or K (v⁴ − v0⁴) | shifted so c_X cannot rescale the mass ratio |
| REL5_3 | 5 | REL5_1 with one c_Ω and k3 v³ in both Ω | |
| REL6 | 6 | REL5_1 + k3 v³ in both Ω | |
| REL5_2v | 5 | as REL5_3, k3 in Ω_φ only | |
| REL5_4_new | 5 | c_X v + K_F v⁴ (fluxes), K_Ω v⁴ (frequencies) | |
| LEAD5_3 | 5 | C + D_X v³ | lead shape, one shared amplitude |
| LEAD6_3 | 6 | (C_F, C_Ω) + D_X v³ | |
| LEAD8_3 | 8 | C_X + D_X v³ | |
| **LEAD7_CO** | 7 | **C_X + D_X v³ with C_Ωφ = C_Ωr** | the GPU form of EMRI/IMRI_LEAD7_LM (flux.py on LEAD7_CO) |
| LEAD7_DO | 7 | C_X + D_X v³ with D_Ωφ = D_Ωr | |
| LEAD6_CDO | 6 | both shared | |

## Scripts

| file | what it does | writes |
|---|---|---|
| `forms_v3.py` | the forms; `--rates`: expected coefficients from a linear fit to the 1PA rates along every grid track; `--dephase`: one trajectory per form at the injection with those coefficients | `results/rates.json`, `results/dephase_{grid}_idx{p}.json` |
| `phase_fit_v3.py` | the CPU fit of one form at one point (below) | `results/phase_fit_{grid}_idx{p}_{form}.json` |
| `prior_fit_v3.py` | the same free fit with a Gaussian prior on the coefficients | `results/prior_fit_{grid}_idx{p}_{form}_{dirs}_k{k}.json` |
| `check_v3_wiring.py` | flux.py on PN_v_3 adds exactly REL5_1 (rates, GR limit, trajectories) | `logs/check_v3_wiring.log` |
| `batch_v3.sh`, `batch_phase_fit_v3.sh`, `batch_prior_fit_v3.sh` | PBS wrappers (CPU work, one process per point and form) | `logs/` |

### How the CPU fit works (`phase_fit_v3.py`)

The residual is the difference of Φ_φ and Φ_r between the 1PA signal and the template at 400 times up to 0.99 of
the signal's end. It is minimised with `scipy.optimize.least_squares` in two stages:

1. **at_injection**: physical parameters held at the injection, only the coefficients fitted. The starting
   coefficients come from a linear fit to the 1PA rates (`forms_v3.fit`); that is the only place the rates enter.
2. **free**: coefficients and m1, m2, a, p0, e0, Φ_φ0, Φ_r0 all fitted, starting from stage 1. The shifts of the
   physical parameters are the bias proxy, r = |0PA bias| / |shift|, r > 1 better than 0PA.

A trial that plunges before the last comparison time gets a flat residual of 1e3. least_squares sometimes stops
early at a local minimum (REL5_4_new contains REL5_1 but ended with a worse residual at 8 IMRI points).

`prior_fit_v3.py` adds one residual row per chosen coefficient direction (u1, w_m2), built from J^T J of the
phase residual at the injection and centred on the at-injection coefficients, with width k data sigmas.

## What was run

| run | points | result |
|---|---|---|
| rates, dephase | all 50 tracks; EMRI 0, 4, 7, 19, IMRI 0, 4 | REL5_1 the best compact relative form; seeds for the GPU |
| REL5_1 | EMRI 25, IMRI 25 | starts and prior centres for EMRI/IMRI_REL5_LM |
| 0PA, B, REL5_1S | EMRI 11, IMRI 10 (0PA) | the 0PA fits are the CPU reference for r; REL5_1S matches the phases 3–9× better but moves the parameters more |
| REL5_3, REL6, REL5_2v, REL8_1 | IMRI 0, 3, 4, 8, 9, 14, 19, 24 | none fixes the a = +0.9 spin bias |
| REL5_4_new | IMRI 25 | all five r ≥ 1 at 11/25 (REL5_1 15/25) |
| prior fits, REL5_1 | EMRI 0, 4, 16, 19 | helps only idx16 |
| LEAD5_3, LEAD6_3, LEAD8_3 (jobs 720070/1) | EMRI and IMRI 0, 3, 4, 7, 9, 12, 14, 19, 24 | all five r ≥ 1 (CPU reference): LEAD8_3 17/18, REL5_1 10/18, LEAD6_3 10/18, LEAD5_3 8/18 |
| LEAD7_CO, LEAD7_DO, LEAD6_CDO (job 720077) | the same 18 points | LEAD7_CO 16/18, LEAD7_DO 13/18, LEAD6_CDO 7/18: the frequencies can share the amplitude, not the v³ slope |
| LEAD7_CO, the other points (jobs 720146/7) | EMRI 25, IMRI 25 | table below |
| REL4_1 (job 735746, 2026-11-26) | IMRI 25 | all five r ≥ 1 (GPU reference) at **0/25** (REL5_1 15/25, LEAD7_CO 16/25); m2 fails at 25/25, e0 20/25, m1 18/25; phases 2–100× worse than REL5_1 (worst at a ≥ 0); at a = +0.9 the frequency coefficients collapse to ≈ −1…0. No IMRI_rel_4 GPU run made (on hold) |
| REL4_1 + N(0, σ²) on each coefficient (`prior_fit_v3.py --sigma`, `batch_prior_zero_v3.sh`; jobs 735749, 735755) | IMRI 0, 3, 4, 7, 9, 12, 14, 19, 24 at σ = 1, 3, 10, 30; σ = 3 at all 25 | all five r ≥ 1 (GPU reference): σ 1 3/9, σ 3 5/9, σ 10 1/9, σ 30 0/9; **σ = 3 at all 25: 17/25** (a = −0.9 5/5, −0.5 4/5, 0 4/5, +0.5 3/5, +0.9 1/5); vs the CPU 0PA fits 8/10. Coefficients end at |c| ≲ 0.35 (template close to 0PA). Caveats: σ = 10, 30 stop at a worse local minimum (prior term ≪ phase term, yet c far from the free fit); the CPU 0PA fits are not fully converged (σ = 1–3 fit the phases better with c ≈ 0); the phase residual has no noise weighting, so σ has no likelihood meaning |
| REL4_PE13 = pdot += η pdot_0PA (c_p1 v + c_p3 v^3), edot += η edot_0PA (c_e1 v + c_e3 v^3), no frequency deviation (jobs 740730 EMRI, 740731 IMRI, 2026-11-29; `batch_phase_fit_v3.sh`, FORMS=REL4_PE13). Replaces a 2-coefficient v^3-only try (jobs 740723, 740724, deleted before running) | EMRI 25, IMRI 25 | all five r ≥ 1 (GPU 0PA reference) at **0/25 EMRI, 0/25 IMRI** (REL4_1 4/25, 0/25; REL5_1 12/25, 15/25; LEAD7_CO 24/25, 16/25). m2 fails at 22/25 EMRI and 24/25 IMRI, e0 at 25/25 IMRI. Phase residuals better than REL4_1 at a = +0.9, worse at most a < 0 points (no frequency freedom). The v and v^3 coefficients of a rate nearly cancel (e.g. IMRI c_e1 ~ +10^2..10^3, c_e3 ~ -10^3..-4e4): a strongly degenerate pair |

All five r ≥ 1, free fits without prior. "GPU reference" uses the 0PA LM best fits
(`EMRI_1PA_PN_DEV/results/best_fits.json`, `IMRI_REL5_LM/baseline/best_fits.json`); "CPU reference" uses the 0PA
fits of this folder, so both sides come from the same optimiser (the fairer test of the form).

| grid | reference | REL5_1 | LEAD7_CO | LEAD7_CO fails |
|---|---|---|---|---|
| EMRI | GPU, 25 points | 12/25 | **24/25** | idx4 a 0.93 |
| EMRI | CPU, 11 points | 7/11 | **11/11** | — |
| IMRI | GPU, 25 points | 15/25 | **16/25** | idx7 m2 0.91, 8 e0 0.84, 9 a 0.90, 11 e0 0.89, 13 e0 0.60, 14 m2 0.59, 19 a 0.32, 22 e0 0.65, 24 a 0.03 |
| IMRI | CPU, 10 points | 5/10 | **7/10** | idx13 e0 0.84, 19 a 0.78, 24 m2 0.50 |

REL5_1 fails mostly on m2; LEAD7_CO removes most of that. Its remaining IMRI failures are e0 near misses and the
spin at a = +0.9 with e0 ≥ 0.3.

The CPU fits are read by the GPU folders (`config.CPU_FIT`) as LM starts and prior centres.
