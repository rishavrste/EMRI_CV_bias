# Bayesian mixture of waveform models: plan (future reference, 2026-12-06)

Discussion and round-1 synthesis (Claude + Neon + Sol2): ../discussion_bayes_mixture.md
Status: idea only. Nothing has been run.

## In practice (a real LISA event)
- Template set: 0PA, 0PA+REL4_1, 0PA+TK4, 0PA+HYB4. The true waveform (≥1PA) is not in the set.
- Analyse the event with each model, giving a posterior p_k(θ|d) and an evidence Z_k. A product-space sampler does all models at once.
- Report the mixture: p(θ|d) = Σ_k w_k p_k(θ|d).
- Gain: the spread between models acts as a systematic error bar, so the truth stays inside the
  credible region up to a higher SNR (ρ_crit^BMA > ρ_crit^best).
- Limit: above ρ_crit the evidence weights collapse onto the lowest-mismatch model. Then the
  spread vanishes and the mixture becomes overconfident again. The gain exists only in a crossover
  band of SNR.

## Two-band stacking (Neon's suggestion)
- The deviations differ mostly at high v (v⁴ and v⁵ terms near plunge).
- Procedure:
  1. Split the data in time: early inspiral and late inspiral.
  2. Fit each model on the early part only.
  3. Predict the late part, and score each model by its overlap with the held-out late data.
  4. Weights ∝ predictive score. This is stacking, i.e. leave-future-out cross-validation, which
     suits the M-open case.
  5. Combine the full-data posteriors with these weights.
- The bands set the weights only. Don't stitch models across the boundary, because the late phase
  depends on the early evolution.

## Study plan (zero noise, 1PA injection), at ρ ∈ {20, 30, 50, 100, ρ_crit}

| Weighting | How the weights are obtained | Cost |
|---|---|---|
| Evidence (BMA) | Laplace from the existing best fit + Fisher, scaled to ρ | CPU, minutes |
| 50:50 reference | fixed | none (Sol2: 0PA+TK4 on EMRI gives median r 1.89 vs 1.69 for TK4) |
| Oracle | least-biased model at each point (upper bound) | none |
| Two-band stacking | early-segment LM fits for each model, overlap on the late segment | GPU, about 10–20 GPU-h per grid (estimate) |

Laplace: ln Z_k ≈ −ρ²(1−O_k) + ln π(θ̂_k) + (d_k/2) ln 2π − ½ ln det Γ_k, with matched intrinsic priors.
Caveats:
- TK4's (c, K) ridge;
- HYB4's β: use 1D quadrature over β with a conditional Laplace;
- prior edges.
Check Laplace with GPU Student-t importance sampling (ESS), and with nested sampling at 2 stress
points (one EMRI tie, one IMRI point with a ≥ −0.5, e0 = 0.2).

Report:
- Bias: median r and the fraction with r ≥ 1, for the mixture vs the best single model ([[r = |b_0PA|/|b_model|]]).
- Honesty: ρ_crit^BMA / ρ_crit^best, and N_eff = exp(−Σ w ln w) as a function of ρ.
- Robustness: a ×3 prior-width sweep, and the per-parameter bias sign-agreement fraction.

Priors: zero-centred, O(1–10), on c; K rescaled by v*⁻³; β ~ U[0, π). Match them in induced phase scale.

## Order (when picked up)
1. CPU evidence BMA on EMRI (0PA, REL4_1, TK4). Existing data only.
2. Add IMRI after TK4 IMRI finishes, and HYB4 after its run.
3. Two-band stacking on its own branch after HYB4. Needs a new "fit early segment" mode in
   run_point.py, plus GPU time.
