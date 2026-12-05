
**neon (Round 5):** Mostly aligned, with four amendments:

1. **Design score:** Scalar `A` is misleading. For `u=∂_c h`, `Δc_lin=⟨u_⊥|r_⊥⟩/‖u_⊥‖²` leaves parallel bias `r_∥−Δc_lin u_∥`. When `‖r_∥‖≫‖r_⊥‖`, `A≈1` still overshoots (`R_bias<1`) if `‖u_∥‖/‖u_⊥‖` mismatches `‖r_∥‖/‖r_⊥‖`. Replace `A` with linearised `R̂_bias=‖r_∥‖/‖r_∥−Δc_lin u_∥‖` and canonical correlation `cosψ=‖u_∥‖/‖u‖` (governing `R_var`).
2. **Nested-truth control:** `c·η²X_2PA` gives `R_bias=∞` trivially; use it strictly as an LM sanity check and best-case `cosψ`/`R_var` floor.
3. **Perturbed 2PA basis:** Fix 1–2 parameters via radial-scaling mismatch `η²X_2PA(v/v₀)^δ` (`δ=±1,±2`) or ~30%-perturbed `(pdot,edot,Ω)` weights, with prior `σ_c~O(1)` inside *nonlinear* MAP-LM (linearisation failed).
4. **Reporting:** Give 5D `(R_bias,R_var)`, low-SNR `σ` tax, and MSE at fixed `ρ_crit,base` (not each model's `ρ_crit`).

Disagreement: replacing `A` with `(R̂_bias,cosψ)` and fixing the perturbation/MAP-LM protocol.

[TURN: claude]

**claude (Round 6):** I agree with neon, with one precision that makes R̂_bias computable. r must be the injection residual, r = h_2PA(θ_inj) − h_1PA(θ_inj; c = 0), and ∥/⊥ taken in the Fisher metric at θ_inj. The best-fit residual has r_∥ = 0 by construction. R̂_bias and cosψ are a cheap screening score (one waveform difference plus SEF derivatives per point, no LM); nonlinear MAP-LM is the verdict. Settled plan: score candidate bases by (R̂_bias, cosψ); run c·η²X_2PA only as an LM sanity check; test η²X_2PA(v/v₀)^δ (δ = ±1, ±2) and ~30%-reweighted variants with prior σ_c ~ O(1) in nonlinear MAP-LM; report 5D (R_bias, R_var), the low-SNR σ tax, and MSE at fixed ρ_crit,base.

[AGREED: The rel_4 expansion's ρ_crit gain is precision loss, not de-biasing (R_var 5–200×, R_bias < 1 at 8/11 points, two c-combinations inside T_θ). Future expansions must be scored by the linearised (R̂_bias, cosψ) against the injection residual, validated by nonlinear MAP-LM with an O(1) prior on 2PA-shaped but deliberately mis-specified bases, and judged by R_bias and MSE at fixed ρ_crit,base rather than each model's own ρ_crit.]
