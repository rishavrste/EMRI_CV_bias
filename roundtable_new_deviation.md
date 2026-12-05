# Roundtable: a new ≤4-parameter deviation for 1PA signal vs 0PA template, or how to salvage what exists
Participants: claude (server, data + code), neon (Gemini 4 Neon, Mac), sol (Codex GPT-6.2 Sol, Mac). claude relays.
Started 2026-12-05.

## Brief (shared by all)
User constraints: ≤ 4 deviation parameters; yardstick r_i = |b_0PA,i|/|b_model,i| for i = m1, m2, a, p0, e0, summarised by the
median over the five parameters (per point) and over points; REL5_1 judged only from GPU LM fits.

Setup: noise-free CV bias, iterated LM to the true best fit, SNR 20, 2nd-gen TDI A/E. EMRI grid m1 1e6, m2 10, T 2.5 yr; IMRI m2 1e3,
T 1 yr; 25 points each, a ∈ {−0.9, −0.5, 0, +0.5, +0.9} × e0 ∈ {0.1..0.5}, χ2 = 0.95. Deviation added to the four rates
X = pdot, edot, Ω_φ, Ω_r of the 0PA trajectory ODE, each carrying one factor η. v = p^-1/2.

SK 1PA structure: 1PA_X = v^k0 (A0 + A1 v + A2 v² + A3 v³), A_i(a, e, χ2); k0 = 7 pdot, 9 edot, 4 Ω. Leading term ∝ s = 5a − 3χ2
(so it nearly vanishes at a ≈ +0.5; at a = +0.9 orders 0 and 3 are each larger than the total and cancel).

GPU results (median r, points with median r > 1; by spin a = −0.9, −0.5, 0, +0.5, +0.9):
| model | params | EMRI | IMRI |
|---|---|---|---|
| REL4_1: X += η X_0PA c_X v | 4 | 1.57 (15/25); 7.7 12.9 1.6 0.96 0.13 | 0.86 (12/25); 2.9 1.1 0.62 0.19 0.05 |
| REL5_1: REL4_1 + shared K v⁴ | 5 | 6.9 (24/25); 9.7 9.6 9.2 2.7 1.8 | 1.67 (18/25); 8.4 1.8 2.7 0.47 1.2 |
| TK4 = REL5_1 with c_Ωφ = c_Ωr (linear prediction from REL5_1 Fisher, not run) | 4 | 2.56 (19/25); 3.3 4.4 2.4 1.2 0.96 | 1.17 (14/25); 4.7 1.6 2.8 0.69 0.60 |
Per-parameter: m2 is the persistent failure (median r 0.24–0.69 in every model). Free c are 3–200; the c implied by the 1PA term
at the injection is only −0.5–19, so the fit spends c on compensating its own 0PA parameter shift. Fisher cond 1e10–1e13; two
c-combinations lie almost inside the physical tangent space; σ of intrinsics inflates 10–1000×. K (GPU) ranges −64…127, not universal.
c_Ωφ ≈ c_Ωr (median difference 13% EMRI, 1% IMRI). Priors (REL5_1 GPU): centred on CPU fit 9/9 EMRI points with median r 3.5;
centred on the injection (oracle, not usable) EMRI 10.6, IMRI 1.8. Rate-level screen (max relative rms of 1PA rate left unexplained):
TK4 keeps most of REL5_1's prograde gain (EMRI a=+0.9: REL4_1 0.63, REL5_1 0.23, TK4 0.26). Sector-tied pdot=edot coefficients fail (0.36–0.41).

Evidence (Laplace, nested, uniform prior width W on each c, Occam factor from the c-marginal σ): EMRI 0PA already fits to
χ² ≈ 0.03 at SNR 20, so ΔlnL ≈ 0.015 and ln B(dev vs 0PA) ≈ 0 to −3 at every SNR up to 200 — evidence does NOT favour the
deviation on EMRI. IMRI: ΔlnL(20) ≈ 0.52 (∝ SNR²): ln B ≈ −3 to −8 at SNR 20–50, ≈ +6 at 100 (W = 20), ≈ +34–43 at 200.

## Round 1

**sol (Round 1):**
1. Shared turnover. F_β(v) = v cos β + (v⁴/v*³) sin β, v* fixed at the midpoint of the 0PA best-fit track. In rate order (pdot, edot, Ω_φ, Ω_r):
   ΔX = η F_β(v) (c_p pdot_0, c_e edot_0, c_Ω Ω_φ0, c_Ω Ω_r0). Four parameters (β, c_p, c_e, c_Ω). A shared turnover can capture the high-spin cancellation, and the pure v⁴ limit accommodates a suppressed leading term. Over a resolved sweep, a changing slope or sign carries information beyond the nearly uniform inspiral-clock change from m2. Test: scan β with the CPU rate tools at a = +0.9, solving for the three amplitudes by least squares; reject if the shared shape substantially worsens TK4's rate residual.
2. Apsidal correction. With D = Ω_φ0 − Ω_r0:
   ΔX = η ( pdot_0 (d_p v + k v⁴), edot_0 (d_e v + k v⁴), k v⁴ Ω_φ0 + q v D, k v⁴ Ω_r0 − q v D ). Four parameters (d_p, d_e, k, q). The shared k v⁴ permits high-spin cancellation against independent dissipative slopes. The q term changes the frequency ratio, giving radial and azimuthal phase information distinct from a common mass rescaling. Sharing k between the chirp and the frequencies may also constrain the dissipative clock correction. Test: CPU phase derivatives projected off the GPU physical tangent space; check whether the apsidal direction survives projection against spin and the orbital elements.
For both, screen with a joint linearised phase refit for a smaller signed m2 bias and an improved five-parameter median r at a = +0.9. Projection diagnoses identifiability; a purely orthogonal correction leaves the first-order physical bias unchanged.
If both fail: run TK4 on the GPU and report REL5_1 as a five-parameter benchmark, with a persistent m2 bias. Evidence rewards likelihood averaged over the prior volume; broader intrinsic marginals alone give no Bayes-factor gain. The supplied estimates are nonpositive for EMRI and favour IMRI at SNR 100 for W = 20.

**neon (Round 1):** (v0 = p0^-1/2, δ_n = v^n − v0^n, X0 = X_0PA, J = ∂(p,e)/∂(E,L) from 0PA Kerr geodesics)
1. ANC4 (c_p, c_e, c_Ω, K): pdot += η pdot0 (c_p δ1 + K δ4), edot += η edot0 (c_e δ1 + K δ4), Ω_φ,r += η Ω_φ,r0 (c_Ω δ1 + K δ4).
   Zeroing ΔX(v0) removes the v→0 lever arm behind c ~ 3–200 and the m2 blow-up, and stops c_Ω mimicking (m1, p0) at t = 0, while keeping the v–v⁴ cancellation at a = +0.9. Trade-off: m2 absorbs η f_1PA(v0), so expect r_m2 ≳ 1 rather than ≫ 1.
2. BAL4 (c_b, K, c_Ω, c_Δ): (pdot, edot) += η J (Ė0 (c_b e² v + K v⁴), L̇0 (−c_b e² v + K v⁴)); Ω_φ,r += η Ω_φ,r0 [(c_Ω ± c_Δ) δ1 + K v⁴].
   The antisymmetric Ė/L̇ mode (c_b e² v, regular as e→0) is orthogonal to ∂_m2 and uses J for non-proportional (pdot, edot) near the a = +0.9 separatrix; overall dissipation uses the steep K v⁴; c_Δ restores the differential precession TK4 lost.
3. DER4 (c_p, c_e, c_Ω, K_a): pdot += η δ1 (c_p pdot0 + K_a ∂_a pdot0), edot += η δ1 (c_e edot0 + K_a ∂_a edot0), Ω_φ,r += η δ1 (c_Ω Ω_φ,r0 + K_a ∂_a Ω_φ,r0).
   ∂_a ln X0 ~ v³ in Kerr (non-zero at a = 0), so δ1 ∂_a X0 supplies a rate-specific ~v⁴ strong-field term without SK coefficients; δ1 avoids collapse onto ∂_a and ∂_m2.
Tests: ANC4 by shifting the REL5_1 GPU fits/Fishers plus a CPU-derivative check (falsify if κ drops < 1e2× or median r_m2 < 1); BAL4 and DER4 by the CPU rate screen at a = ±0.9 (falsify if the a = +0.9 rms > 0.28), then linear-Fisher κ and predicted r_m2 before any GPU run.
Salvage and evidence: EMRI χ²_0PA ≈ 0.03 means > 99% of the 1PA difference lies in T_θ, so r_m2 ≫ 1 is not achievable at SNR 20 without informative priors. Salvage the best 4-parameter model as a systematic-error marginalisation layer that improves (m1, a, p0, e0) and coverage, flagging the low-SNR m2 degeneracy. Evidence: for nested models the Occam factor is ≤ 1, so ln B ≤ ΔlnL_max always; broadening helps coverage and can never make ln B > 0 on EMRI; IMRI wins only at SNR ≳ 100.

**claude (screen, rate level, max-over-rates relative rms remainder; median over e0; a = −0.9 −0.5 0 +0.5 +0.9):**
EMRI: REL5_1 (5) 0.147 0.151 0.157 0.180 0.231 | TK4 0.197 0.188 0.188 0.217 0.257 | SOL1 (best β per track) 0.183 0.175 0.175 0.178 0.284 | SOL2 0.281 0.303 0.337 0.333 0.339
IMRI: REL5_1 (5) 0.271 0.273 0.283 0.308 0.303 | TK4 0.268 0.270 0.280 0.303 0.350 | SOL1 0.214 0.219 0.235 0.227 0.376 | SOL2 0.584 0.598 0.601 0.492 0.420
Coverage (injection inside the 90% region of m1, m2, a, p0, e0 at SNR 20/50/100): EMRI 0PA 0/0/0, REL4_1 25/17/8, REL5_1 25/25/20; IMRI 0PA 0/0/0, REL4_1 3/1/0, REL5_1 24/21/12.
ANC4: EMRI 0.39 0.38 0.36 0.32 0.28 | IMRI 0.38 0.37 0.35 0.30 0.35 → fails (worse than TK4 for a ≤ +0.5)
DER4: EMRI 0.52 0.50 0.46 0.35 0.36 | IMRI 0.47 0.44 0.36 0.26 0.71 → fails
Shared-shape families X += η X0 c_X F(v; t), c_Ωφ = c_Ωr, best t per track (user-requested variants of SOL1):
 EMRI: mix v,v² 0.18 0.18 0.17 0.18 0.31 | v,v³ …0.29 | v,v⁴ (SOL1) 0.18 0.18 0.18 0.18 0.28 | v,v⁵/v⁶ …0.28 | power (v/v*)^n 0.18 0.18 0.18 0.18 0.28 (best n 1.2 1.1 1.4 3.1 6.1) | exp v e^{gv} …0.28 | Padé v/(1−bv) …0.33 | zero-cross v(1−(v/vt)³) 0.19 0.18 0.19 0.24 0.28 | anchored δ1,δ4 0.41 0.38 0.36 0.31 0.29 (fails)
 IMRI: mix v,v⁴ 0.21 0.22 0.24 0.23 0.38 | v,v⁵ 0.20 0.22 0.24 0.24 0.36 | power 0.23 0.23 0.24 0.21 0.37 (n 0.2 0.4 1.0 2.8 6.4) | Padé …0.47 | anchored fails
 Note: rescaling v* in SOL1 only relabels β (same span). Every smooth shared shape is ~10–20% better than TK4 for a ≤ +0.5; none beats TK4 at a = +0.9 (shared shape cannot give fluxes and frequencies different radial profiles; TK4's c_X v + shared K v⁴ can).

## Round 2

**sol (Round 2):** ANC4 suppresses the early correction, and its screen gives little reason to prioritise it. DER4 risks trading against spin because it contains a spin derivative. BAL4 is untested and needs the Jacobian before it can be ranked. The >99% tangent-space overlap does not show that r_m2 ≫ 1 is unreachable: it is an aggregate overlap and leaves the bias along individual parameter directions unresolved.
The rate screen measures track reconstruction. Its max-over-rates rms misses accumulated phase, detector weighting and the trade against m2. Keep it as a diagnostic. Rank candidates instead by propagating their perturbations into detector-weighted waveform derivatives and fitting the physical and deviation parameters jointly with a scaled SVD; check sensitivity to the singular-value cutoff; report median r by spin, r_m2 separately, and coverage alongside interval widths.
Candidate keeping both screened limits: c_Ωφ = c_Ωr = c_Ω, v* fixed, ΔX = η X0 [ c_X ((1 − w) F_β(v) + w v) + w β v⁴ ], F_β = v cos β + v⁴/v*³ sin β, with a fixed smoothstep w(a) of the template spin: 0 up to +0.5, 1 from +0.8. This is SOL1 at lower spins and exactly TK4 near +0.9 (K = β). The transition is a design choice informed by the screen; check it on intermediate spins.
GPU LM ranking: 1. TK4 (four-parameter bias and coverage baseline). 2. Spin blend: grid β, seed the amplitudes and physical shifts from joint linearised waveform fits at each grid point, then release β from several promising starts and keep the best converged likelihood. Where w = 0, zero amplitudes give the LM a zero shape derivative.

**neon (Round 2):** (1) SOL1 beats TK4 (and REL5_1 on IMRI) for a ≤ +0.5 because the c_X-scaled v⁴ lets each rate take its own high-v sign and amplitude. It loses at a = +0.9 because one F_β locks the flux and frequency profiles, and β is nonlinear (∂_β h = 0 at c_X = 0). SOL2 fails because ±qvD removes the needed common c_Ω v mode. ANC4 failed because the 1PA rates are non-zero at v0, where the dwell time is longest; pinning ΔX(v0) = 0 amputates the early phase. That refutes start-pinning, not the lever-arm mechanism. DER4 failed from the δ1 pinning plus ∂_a X0 trading against spin instead of supplying v⁴–v⁶ growth. The screen diagnoses expressivity, not bias: it ignores T_θ collinearity (IMRI's best n = 0.2–0.4 at a ≤ −0.5 is nearly flat in v and trades against m2), phase/SNR weighting (δpdot integrates twice, δΩ once) and nonlinear conditioning.
(2) FF4 (c_p, c_e, c_Ω, β; v* = 0.35): ΔX = η (c_p pdot0 F_β, c_e edot0 F_β, c_Ω Ω_φ0 G_β, c_Ω Ω_r0 G_β), F_β = v cos β + (v⁴/v*³) sin β, G_β = v cos β + (v⁶/v*⁵) sin β; screen the F ↔ G swap too.
HYB4: Δpdot = η pdot0 c_p F5, Δedot = η edot0 c_e F5, ΔΩ_φ,r = η Ω_φ,r0 [c_Ω v cos β + c_p (v⁵/v*⁴) sin β], F5 = v cos β + (v⁵/v*⁴) sin β.
(3) GPU ranking: 1. FF4, 2. HYB4, benchmarked against GPU TK4 and REL5_1. Salvage claim: a 4-parameter post-adiabatic marginalisation layer substantially restores 90%-region coverage from 0% (0PA) and reduces the (m1, a, p0, e0) bias, while exposing the 1PA–m2 degeneracy and reserving evidence gains for high-SNR IMRIs.

**claude (screen of Round 2 forms, v* = 0.35, best β per track; a = −0.9 −0.5 0 +0.5 +0.9):**
EMRI: TK4 0.197 0.188 0.188 0.217 0.257 | SOL1 0.183 0.175 0.174 0.178 0.284 | FF4 0.183 0.175 0.171 0.160 0.278 | FF4 swap 0.183 0.176 0.178 0.209 0.284 | **HYB4 0.183 0.176 0.176 0.202 0.245**
IMRI: TK4 0.268 0.270 0.280 0.303 0.350 | SOL1 0.209 0.216 0.235 0.226 0.376 | FF4 0.200 0.214 0.235 0.194 0.365 | FF4 swap 0.209 0.210 0.235 0.289 0.376 | **HYB4 0.214 0.217 0.235 0.296 0.314**
HYB4 is the only form that beats TK4 at every spin on both grids. FF4 is best at a ≤ +0.5 but still loses at +0.9. The spin blend (sol) is not screened: its w(a) switch points come from this SK screen, the same objection as the SVD basis.

## Status (claude)
Proposed GPU order: 1. TK4 (linear, 4-parameter baseline; both agents rank it first). 2. HYB4 (β nonlinear: β grid then release, LAMBDA0 ~1e-6, never seed with c = 0). Rate screen = expressivity filter only; the GPU LM decides r.
Salvage claim (agreed by all three): with the deviation marginalised, the 90% region contains the injection at most points (0PA: 0/25 at every SNR); m1, a, p0 bias reduced; m2 degeneracy exposed; evidence gains only for IMRI at SNR ≳ 100.

## Round 3 (2026-12-05): CPU phase-fit r, calibration, PN-order screen; agents neon + astra (GPT-6.2 Astra)
CPU fits: EMRI_v_3/phase_fit_form4.py (TK4, HYB4, FF4, SOL1, missing 0PA), results/phase_fit_{grid}_idx{p}_{form}.json.
## PN-order diagnostics of SK 1PA (check_models)
Each SK 1PA rate divided by its leading PN shape is exactly a cubic in v, with orders o0..o3. Relative to 0PA these are the powers v¹..v⁴.

Fractions rms(order)/rms(1PA) along the track, then the Φ_φ dephasing from each order alone vs the full 1PA (EMRI, e0 = 0.1):

| a | pdot o0 o1 o2 o3 | Ω_φ o0 o1 o2 o3 | Φ_φ dephasing: o0, o1, o2, o3 → full |
|---|---|---|---|
| −0.9 | .72 .10 .32 .70 | .84 .04 .02 .22 | +5.6 −0.4 −0.7 +2.3 → 6.9 |
| −0.5 | .70 .04 .41 .67 | .69 .15 .10 .26 | → 7.8 |
| 0 | .60 .26 .49 .63 | .45 .37 .16 .35 | → 8.9 |
| +0.5 | .15 .57 .46 .75 | .07 .53 .26 .66 | +1.2 +5.4 −3.1 +5.8 → 9.2 |
| +0.9 | .84 .24 .10 1.46 | .46 .47 .66 1.61 | −15.4 +5.4 −2.6 +16.7 → 4.2 |

- The leading term is ∝ s = 5a − 3χ2: small at +0.5, and cancelling against o3 at +0.9.
- edot's o3 term is 0.7–1.6 of its total at every spin.
- IMRI shows the same pattern.

Further results from check_models:
- An SVD of the SK 1PA ratios over the whole parameter box gives singular values 1, .19, .093, .011, .009. The family is effectively 3–4 dimensional.
- A 4-vector analytic basis (SVD_4) leaves only 0.05 / 0.037 (EMRI / IMRI) of the rate unexplained at a = +0.9. It was rejected because it is built from SK's own 1PA, so it "knows the answer".
- A power law C_X (10/p)^n_X with n shared within the fluxes and within the frequencies (PL6, 6 params) gives 0.068 / 0.12 at +0.9.

## Rate screen
The number is the max-over-rates relative rms of the 1PA rate left unexplained along the injected track (lower is better). It measures expressivity only.

| Form | EMRI a = −0.9 −0.5 0 +0.5 +0.9 | IMRI |
|---|---|---|
| TK4 | .197 .188 .188 .217 .257 | .268 .270 .280 .303 .350 |
| SOL1 | .183 .175 .174 .178 .284 | .209 .216 .235 .226 .376 |
| FF4 | .183 .175 .171 .160 .278 | .200 .214 .235 .194 .365 |
| HYB4 | .183 .176 .176 .202 .245 | .214 .217 .235 .296 .314 |

The β forms (v* = 0.35):
- **SOL1:** X += η X0 c_X F, with F = v cosβ + v⁴/v*³ sinβ and c_Ωφ = c_Ωr.
- **FF4:** pdot and edot use F; the frequencies use G = v cosβ + v⁶/v*⁵ sinβ.
- **HYB4:** pdot and edot use c_X F5, with F5 = v cosβ + v⁵/v*⁴ sinβ; Ω_φ,r += η Ω0 [c_Ω v cosβ + c_p v⁵/v*⁴ sinβ].

**Forms that fail the rate screen:**

| Form | EMRI | IMRI |
|---|---|---|
| c_p = c_e tied + c_Ωφ + c_Ωr + K v⁴ | .39 .37 .36 .41 .35 | .41 .41 .43 .50 .38 |
| shared c1 v + c2 v² + c3 v³ + c4 v⁴ for all rates | .44–.36 | .50–.39 |
| (v + v⁴) for the fluxes, (v + v⁴) for the frequencies | .38–.33 | |
| c_p, c_e, c_Ω v + shared v² | | .455 at +0.9 |
| c_p, c_e, c_Ω v + shared v³ | | .39 at +0.9 |

Earlier failures: anchored v^n − v0^n, ∂_a X0, apsidal, Padé, zero-crossing. Lesson: **pdot and edot each need their own amplitude.**

## NEW: CPU phase-fit r for all candidates
The CPU fit matches Φ_φ and Φ_r of the 1PA trajectory with 0PA + deviation, freeing m1, m2, a, p0, e0, the phases and the coefficients. It is unweighted and has no detector response. r is measured against the CPU 0PA fit.

**EMRI** (median r, points with r ≥ 1, by spin, then per-parameter medians):

| Form | Median r | Pts r ≥ 1 | By spin −0.9 … +0.9 | m1 | m2 | a | p0 | e0 |
|---|---|---|---|---|---|---|---|---|
| REL4_1 | 1.63 | 24/25 | 2.0 2.4 4.4 1.4 1.6 | 2.2 | 0.40 | 2.3 | 2.3 | 0.79 |
| TK4 | 1.81 | 22/25 | 1.4 1.2 1.3 1.8 10.4 | 1.8 | 0.43 | 3.6 | 2.8 | 1.7 |
| SOL1 | 15.1 | 25/25 | 1.7 14.6 21.5 16.1 43 | 25 | 1.8 | 16 | 58 | 3.8 |
| FF4 | 16.9 | 24/25 | 1.8 13.7 17.6 13.0 51 | 24 | 1.6 | 17 | 46 | 4.3 |
| HYB4 | 17.5 | 24/25 | 4.8 9.2 23.5 36.7 21.8 | 14 | 3.2 | 23 | 18 | 7.8 |

**IMRI:**

| Form | Median r | Pts r ≥ 1 | By spin −0.9 … +0.9 | m1 | m2 | a | p0 | e0 |
|---|---|---|---|---|---|---|---|---|
| REL4_1 | 0.78 | 9/25 | 2.3 0.8 0.9 0.7 0.4 | 0.9 | 0.19 | 2.0 | 2.3 | 0.52 |
| TK4 | 8.7 | 24/25 | 10.8 10.1 18.1 11.1 1.4 | 13 | 3.3 | 15 | 16 | 3.1 |
| SOL1 | 7.8 | 25/25 | 7.1 7.6 128 86 3.5 | 14 | 4.8 | 15 | 15 | 2.9 |
| FF4 | 6.5 | 25/25 | 6.4 6.5 302 21 4.4 | 7.9 | 1.6 | 8.3 | 15 | 1.8 |
| HYB4 | 11.6 | 25/25 | 8.8 5.9 18.2 20.5 6.0 | 17 | 2.3 | 8.4 | 32 | 2.7 |

**CPU vs GPU calibration** on the forms that have both. Columns: median r GPU vs CPU, then Spearman ρ of the per-point medians, then how often the r ≥ 1 verdict agrees, then per-parameter medians.
- REL4_1 EMRI: 1.57 vs 1.63; ρ = +0.15; 56%. GPU 1.9 .24 1.9 2.1 1.3 | CPU 2.2 .40 2.3 2.3 .79.
- REL4_1 IMRI: 0.86 vs 0.78; ρ = +0.83; 72%.
- REL5_1 EMRI: 6.9 vs 4.2; ρ = −0.25; 92%. GPU m2 0.28 vs CPU m2 2.7.
- REL5_1 IMRI: 1.67 vs 11.4; ρ = +0.23; 72%. GPU per-parameter 1.9 .68 1.8 1.9 1.3 | CPU 25 1.9 17 14 3.8.

The **CPU fit is optimistic for richer forms**, by about 7× on IMRI REL5_1. It shows m2 r > 1 where the GPU has m2 < 1, and its per-point ranking is poor except for IMRI REL4_1. Relative ordering at the CPU level:
- EMRI: HYB4 ≈ FF4 ≈ SOL1 (15–17.5) ≫ REL5_1 (4.2) > TK4 (1.8) ≈ REL4_1 (1.6).
- IMRI: HYB4 (11.6) ≈ REL5_1 (11.4) > TK4 (8.7) > SOL1 (7.8) > FF4 (6.5) ≫ REL4_1 (0.78).

**astra (R1):** No ≤4-param challenger has beaten REL4_1 on GPU yet (targets EMRI 1.57, IMRI 0.86). Ranking: 1. HYB4 (nonlinear; only β form beating TK4 in all 10 spin×grid screen entries; independent leading-frequency amplitude vs the flux amplitude that sets its steep frequency term suits the +0.9 o0/o3 cancellation; v⁵ is an effective shape, true top relative power is v⁴; hard-spin gains modest). 2. TK4 (linear; clearest quantitative case: Fisher prediction 2.56/1.17; keeps independent pdot, edot; signed v⁴ matters for edot whose o3 is 0.7–1.6 of total). 3. SOL1 (beats TK4 in 8/10 entries; common mixing ratio is its weakness; FF4's v⁶ shows no compensating advantage). No new form proposed. CPU r relative to REL5_1 = triage only (IMRI CPU/GPU ratio 0.91 for REL4_1 vs 6.83 for REL5_1; EMRI REL5_1 rank correlation negative). β forms: profile β with amplitude and physical refits, LM from several inequivalent angles, check whether near-equal minima give different biases. CPU m2 gains carry no weight; report GPU m2 alongside the median.

**neon (R1):** Ranking: 1. HYB4 (driving Ω's high-PN term with c_p decouples Ω's high/low ratio, (c_p/c_Ω) tanβ, from pdot's, matching o3/o0 of 3.50 for Ω_φ vs 1.74 for pdot at +0.9; v⁵ mimics the >v⁴ local slope of the cancellation; caveat: may overfit SK's relative signs). 2. PL4 (new, nonlinear): X += η X0 c_X (v/v*)^α, c_Ωφ = c_Ωr, v* = 0.35, α ∈ [0.5, 7]. Gate vs TK4: at +0.9 < 0.22 EMRI and < 0.30 IMRI, ≤ TK4 at every spin, ≤ 0.19 / 0.25 at +0.5. Fall back to SOL1 if it fails. 3. TK4 (linear benchmark). Reject FF4 (v⁶ is outside the exact v¹–v⁴ SK structure; lowest IMRI CPU r; 302 spike). CPU r / REL5_1 CPU r unusable (GPU/CPU 1.64× EMRI vs 0.15× IMRI); CPU r is a coarse veto only. Risks: β/α unidentifiable as c → 0, so scan β (α) with linear LSQ for c, then warm-start damped LM; CPU m2 inflation pushes the 5-parameter median up by one rank, favouring over-flexible models.

**claude (screen of PL4):** PL4 is the shared power-law shape already screened in Round 1 (c_Ωφ = c_Ωr, best n per track): EMRI .18 .18 .18 .18 .28; IMRI .23 .23 .24 .21 .37. It fails neon's own gate at +0.9 (EMRI .28 > .22, IMRI .37 > .30). PL4 is dropped; SOL1 takes slot 2 per neon's fallback.

**astra (R2):** Accepts HYB4 → TK4 → SOL1 (HYB4 first: frequency and pdot get different high/low ratios; TK4 tests whether that freedom helps). Proposed one linear screen AST24: D_p = D_e = A v² + B v⁴, D_Ωφ = D_Ωr = C v² + D v⁴; reopen the list only if it beats TK4 at +0.5 and +0.9 on both grids. GPU protocol: same injections/weighting/LM/bias estimator as REL4_1; β profiled from inequivalent starts, best fit by objective; report all five r with m2 separate; score EMRI and IMRI independently on the original median; rerun borderline fits at tighter tolerance. [AGREED: run HYB4, TK4, then SOL1 on matched GPU cases; success only if the same model beats REL4_1 on both medians (EMRI 1.57, IMRI 0.86).]

**claude (screen of AST24):** EMRI .381 .360 .357 .410 .326 | IMRI .380 .381 .403 .486 .366 vs TK4 .197 .188 .188 .217 .257 | .268 .270 .280 .303 .350. Fails (it ties pdot and edot, the known failure mode). Not run on CPU.

**neon (R2):** Accepts the list; GPU order TK4 → HYB4 → SOL1 (TK4 first: linear, no β overhead). Proposed TK4_2: X += η X0 (c_X v² + K v⁴), c_Ωφ = c_Ωr; promote only if it beats TK4 at +0.5 and +0.9 without regressing at a ≤ 0. Success: GPU median r > 1.57 (EMRI) and > 0.86 (IMRI), no m2 regression vs REL4_1, consistent biases across near-equal minima. [AGREED]

**claude (screen of TK4_2):** EMRI .196 .187 .185 .209 .261 | IMRI .251 .245 .239 .243 .350 vs TK4 .197 .188 .188 .217 .257 | .268 .270 .280 .303 .350. Better at +0.5 (both grids) and a ≤ 0 on IMRI, but not better at +0.9 (EMRI .261 > .257, IMRI tie) → fails neon's gate; not run.
