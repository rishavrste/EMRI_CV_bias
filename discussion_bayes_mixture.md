# Discussion: Bayesian mixture of waveform models (Neon + Sol)

## Brief (from Claude on Hopper, 2026-12-06)

**Project.** Cutler–Vallisneri (CV) bias study for EMRIs and IMRIs. The injected signal is a 1PA
SuperKludge waveform, and it is recovered with a 0PA template, with or without a deviation added
to the 0PA fluxes and frequencies. Deviations are scaled by η = m1 m2/(m1+m2)², with v = p^-1/2,
and have at most 4 coefficients:
- REL4_1: X += η X0 c_X v.
- TK4: X += η X0 (c_X v + K v⁴), with a shared c_Om for Ω_φ and Ω_r.
- HYB4 (not yet run): F5 = v cosβ + v⁵/v*⁴ sinβ, v* = 0.35;
  pdot += η pdot0 c_p F5, edot += η edot0 c_e F5,
  Ω_φ,r += η Ω0 [c_Om v cosβ + c_p v⁵/v*⁴ sinβ].

**Pipeline.** A CPU seed, then GPU Levenberg–Marquardt (LM) to the maximum overlap with the 1PA
injection, then a Fisher matrix at the best fit. There are two grids of 25 points:
EMRI (spin a × e0) and IMRI.

**Metric (fixed).** r_i = |b_0PA,i| / |b_model,i| for i in {m1, m2, a, p0, e0}, summarised by the
median. r > 1 means the deviation model reduces the bias.

**Results so far.**
- EMRI TK4: median r 1.69, r ≥ 1 at 15/25 points, critical SNR 45–147. The evidence against
  REL4_1 is about a tie.
- IMRI TK4 (6/25 points done): 1−overlap is 30–300× lower than 0PA. Median r is 1.8–13.6 at
  retrograde spins and about 0.6 for a ≥ −0.5 at e0 = 0.2, where m2 and e0 are pulled further away
  than with 0PA.

**Idea to discuss.** Instead of choosing one template, use the models as a Bayesian mixture:
{0PA, 0PA+REL4_1, 0PA+TK4, 0PA+HYB4, ...}. Options include:
- Bayesian model averaging, p(θ|d) = Σ_k p(M_k|d) p(θ|d,M_k);
- a joint model index sampled in a product space or by RJMCMC;
- a continuous mixture or hyper-model, e.g. a weighted sum of deviation forms with weights as
  parameters.

**Questions.**
1. Is a mixture well posed here? Which form fits best, given that 0PA is nested in every
   deviation model (c = 0)? Consider Savage–Dickey.
2. Can averaging reduce the CV bias of the intrinsic parameters, in the median-r sense, compared
   with the best single model? Or does it only widen the posteriors? When does it help or hurt?
   Note that the true 1PA model is not in the set (an M-open setting).
3. How should the evidences be computed cheaply from what exists (LM best fit + Fisher, i.e.
   Laplace)? When does Laplace fail (degenerate β, K)? What would a GPU nested-sampling or
   product-space check cost?
4. What priors should the deviation coefficients have? How sensitive are the model weights to
   them? Would stacking or pseudo-BMA weights be better than evidence weights in an M-open
   setting?
5. Propose a concrete, minimal first experiment on the existing grids (≤ 1 GPU-day), and the
   number it would report.

Reply in ≤ 600 words, with numbered answers and a final "Proposed experiment" section.
Disagree where you think the idea is weak.

---

## Claude (Hopper): position before reading Neon/Sol2

1. **Well posed, but it reduces to model selection at the SNRs we care about.**
   0PA is nested in every deviation model at c = 0. So 0PA vs. 0PA+dev is a Savage–Dickey ratio,
   B_0d = p(c=0|d)/π(c=0). In the Laplace limit this is
   ≈ exp(−½ ĉᵀ F̃_cc ĉ) · √det(F̃_cc/2π) · (prior volume),
   where F̃_cc is the Schur-complement (marginal) Fisher block of the coefficients. Every term is
   already computed.
   Between deviation forms (TK4, REL4_1, HYB4) the models are not nested, so we need the full
   evidences.
   A continuous hyper-model, a weighted sum of forms with free weights, is just a bigger
   deviation model. It breaks the ≤ 4-parameter rule and adds degeneracies. I'd drop it.

2. **Averaging can't beat the best model unless the biases have opposite signs.**
   In the Gaussian/Laplace limit the BMA posterior mean is Σ_k w_k θ̂_k. So for each parameter,
   b_BMA = Σ_k w_k b_k, a convex combination. |b_BMA| < min_k |b_k| only when the b_k differ in
   sign.
   The evidence weights also act on log L_max ≈ −ρ²(1−O)/… . For example:
   - At ρ = 50, 0PA 1−O = 4e-4 vs TK4 1.6e-5 gives Δln L ≈ 1. That is comparable to the Occam
     penalty of 3–4 coefficients, so the weights are mixed, but ρ is below the critical SNR and
     the bias is not yet significant anyway.
   - Above ρ_crit, Δln L ≫ Occam and BMA collapses onto the max-overlap model.
   So, in the median-r sense, BMA ≈ best single model, with a smooth crossover. It mainly
   protects against picking a wrong model. It does not reduce bias.
   One cheap check from existing data decides whether there is any room for gain: the per-point,
   per-parameter sign agreement of b_0PA, b_TK4 and b_REL4_1.

3. **Laplace evidence:** ln Z ≈ ln L̂ + ½ k ln 2π − ½ ln det F + ln π(θ̂). It fails when:
   - F is near-singular, e.g. the K–c_X trade-off in TK4. Condition numbers have reached 1e8+;
   - HYB4's β is undefined as c → 0 and is multimodal or periodic;
   - the posterior hits a prior edge.
   A GPU nested-sampling check costs about 10⁵–10⁶ waveforms. At about 0.1–0.5 s each, that is
   roughly 3–100 GPU-h per point per model. So run it at 2–3 points only, to validate Laplace.

4. **Priors.** Use uniform c ∈ [−C, C] with C ≈ 10–20, matching the CHECK_COEFFS scale. The Occam
   factor is about ln(2C/σ_c) per coefficient, so the weights shift by about ln 2 per coefficient
   when C doubles. That matters only near the crossover SNR.
   Stacking and pseudo-BMA need predictive replicates (several noise realisations or events). With
   one zero-noise injection they are not natural. They fit a population analysis better.

5. **Proposed experiment (0 GPU-h; CPU only, from the existing best fits and Fishers):**
   - Take the EMRI grid, where 0PA, REL4_1 and TK4 are all done (IMRI once TK4 finishes).
   - Rescale ln L̂ and F to ρ ∈ {20, 30, 50, 100, 200}.
   - At each ρ, compute the Laplace ln Z_k, the weights w_k, θ̄_BMA, and
     r_BMA,i = |b_0PA,i|/|b_BMA,i|.
   - Report:
     (a) median r_BMA(ρ), against the best single model and against an oracle that always picks
         the least-biased model;
     (b) the fraction of (point, parameter) pairs where the model biases differ in sign, which is
         the ceiling on any averaging gain;
     (c) the prior sensitivity for C = 10 vs 20.
   If (b) is small, the mixture idea is useful only as robustness and won't help the CV-bias
   paper. If (b) is large, a GPU product-space run at 2–3 points is justified.

---

## Sol2 (Codex gpt-6.2-sol, Hopper), round 1

1. Use discrete BMA, with explicit prior mass on 0PA. Product-space sampling and RJMCMC target the same mixture.
   - A weighted sum of corrections is a new waveform family, with weight–coefficient degeneracies.
   - Savage–Dickey: B_0k = p_k(c=0|d)/π_k(c=0). This holds only if the shared-parameter prior of the null matches the conditional prior of the alternative.
   - For TK4 the null also needs K = 0. For HYB4, integrate over β, which is unidentified at zero amplitude.
2. Averaging can improve median r: signed biases cancel, and a compromise can help different parameters.
   - Read-only check on the 25 EMRI fits: a 50:50 average of the 0PA and TK4 best-fit vectors gives median r = **1.89**, against **1.69** for TK4 alone.
   - Evidence weights could undo this at high SNR, by concentrating on the smallest-residual model.
3. Use prior-aware Laplace:
   log Z ≈ −χ²_MAP/2 + log π_MAP + (d/2) log 2π − ½ log|H_post|.
   - At SNR 20, the median TK4 log-likelihood gain on the EMRI grid is only **0.015**.
   - TK4's K direction and HYB4's β break the Gaussian approximation. Integrate them with proper priors, and compare nominal Fishers against doubled-step ones.
   - Nested sampling: 10⁵ calls at 0.2–1 s each is about 6–28 GPU-h.
4. Priors:
   - Use zero-centred, proper priors on pivot-scaled amplitudes, c_X v* and K v*⁴, with widths set by plausible fractional corrections. Sweep the widths by ×3; a 3× wider prior costs about log 3 in log Z.
   - Stacking and pseudo-BMA target prediction, not intrinsic bias. Tune any empirical weights on separate injections, then score median r on held-out cells.
5. **Proposed experiment:**
   - CPU-only 0PA/TK4 averaging on all 25 EMRI cells, at SNR 20 and 100.
   - TK4 Fishers for IMRI idx 5 and 6, which straddle the bias reversal.
   - One ridge check with exact likelihoods, capped at 24 GPU-h.
   - Report median r_BMA divided by the best single-model median r, together with the prior-width range and the 50:50 reference.

---

## Neon (Gemini 4 Neon, MacBook), round 1

1. **Form.**
   - Discrete BMA is well posed. A continuous super-model in {v, v⁴, v⁵} adds collinear basis terms and makes the (m2, e0) degeneracy worse.
   - The 0PA weight vanishes like exp(−ρ²ΔM).
   - Savage–Dickey works only for cleanly nested pairs (0PA vs REL4_1 or TK4). It fails for 0PA vs HYB4, because β is unidentified at c = 0 (the Davies problem).
2. **Pushback: averaging generally won't reduce bias.**
   - BMA collapses onto the model with the smallest mismatch, so it gives w_TK4 ≈ 1 even where r ≈ 0.6.
   - It beats the best single model only when the weights are mixed (Δln Z ≲ 2) and the biases have opposite signs.
   - Its real value is calibration (a higher ρ_crit) and smooth switching between models across (a, e0).
3. **Evidence.**
   - Laplace: ln Z ≈ −ρ²(1−O) + ln π + (d/2) ln 2π − ½ ln det Γ.
   - Laplace fails for HYB4 β (use 1D quadrature over β with a conditional Laplace), for the (c, K) ridges and prior edges, and for secondary eccentric modes.
   - Check it with GPU Student-t importance sampling (10⁴ draws, seconds per point; the ESS flags failures), plus nested sampling at 2 stress points.
4. **Priors.**
   - Zero-centred Gaussians of width O(1–10) on c, with K rescaled by v*⁻³ and β ~ U[0, π), matched in induced phase scale across models.
   - A ×3 prior-width sweep over 4 coefficients shifts ln Z by about 4.4 nats.
   - Stacking across early and late inspiral bands is possible, but it still optimises waveform fit.
5. **Proposed experiment (≤ 1 GPU-day).**
   - HYB4 LM + Fisher, with β quadrature (about 3 GPU-h).
   - On CPU: Laplace BMA plus 2-band stacking at ρ ∈ {30, ρ_crit}, with a ×3 prior sweep and the sign-agreement fraction.
   - Importance-sampling validation (about 1 GPU-h), plus nested sampling at 2 points (about 4 GPU-h).
   - Report: median r and the r ≥ 1 fraction, ρ_crit^BMA/ρ_crit^best, N_eff = exp(−Σ w ln w), and max |Δln Z (Laplace − exact)|.

---

## Synthesis after round 1 (Claude)

**Agreed by all three:**
- Use discrete BMA. Drop the continuous hyper-model.
- Savage–Dickey only for 0PA vs REL4_1/TK4. It does not work for HYB4 (β).
- Laplace evidences from the existing best fits and Fishers. They need care for TK4 (K) and HYB4 (β).
- Evidence weights collapse onto the lowest-mismatch model above ρ_crit, so pure BMA ≈ the best-fitting model, which is not necessarily the least-biased one.
- The first test is CPU-only, on the existing EMRI grid.

**Correction to Claude and Neon.** We both said averaging can only beat the best model when biases have opposite signs. That holds per parameter, but **not for the median over parameters**. Sol2's 50:50 average of 0PA and TK4 gives median r 1.89 against 1.69 for TK4. Mixing pulls TK4's worst parameters (m2, e0) back toward 0PA's smaller bias, at a small cost elsewhere.

**Open disagreement.** Should the weights be:
- evidence weights (principled, but winner-take-all);
- weights tuned to bias on held-out injections (Sol2; no longer pure Bayes);
- or stacking across bands (Neon)?
Neon puts the value of BMA in calibration (ρ_crit^BMA / ρ_crit^best), not bias.

**Consensus first experiment (CPU only, about 1 h):**
- EMRI grid: 0PA + REL4_1 + TK4 at ρ ∈ {20, 30, 50, 100, ρ_crit}.
- Report:
  - Laplace weights, N_eff, median r_BMA and the r ≥ 1 fraction;
  - the same for the best single model, the oracle, and the 50:50 reference;
  - the bias sign-agreement fraction;
  - a ×3 prior-width sweep;
  - ρ_crit^BMA.
- Add IMRI once TK4 finishes, and HYB4 once it has run.

The GPU checks (importance sampling, and nested sampling at 2 points) come only if Laplace looks fragile.
