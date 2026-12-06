# TODO — EMRI_CV_bias (updated 2026-12-06)

## Running / waiting
- [x] IMRI TK4 on Hopper: done 2026-12-06 (median r 0.761, 9/25 with r>=1). Committed a064619.
- [ ] SOL1 (non_lin) on Vanda: jobs 1698493–1698520; Vanda tunnel (43776) is down, restart it to check.

## Next
- [x] HYB4 branch pushed by Neon (414eb57).
- [ ] HYB4 on Hopper running (EMRI 751864–751870, IMRI 751871–751877), submitted 2026-12-06.
- [x] TK4 results committed (a064619).
- [x] TK4 a064619 pushed to origin via Neon.

## Ideas
- [ ] **Bayesian model mixture over waveform models.** Don't pick one template (0PA, 0PA+TK4,
      0PA+HYB4, 0PA+REL4_1, ...); combine them as a mixture with model index k and weights w_k:
      p(θ|d) = Σ_k p(M_k|d) p(θ|d,M_k)  (Bayesian model averaging), or with a hierarchical
      weight/indicator sampled jointly (product-space / RJMCMC).
      Questions to settle:
      - Does averaging reduce the CV bias of (m1, m2, a, p0, e0) against a 1PA injection, in the
        median-r sense, compared with the best single model?
      - Evidences: Laplace/Fisher estimate at each best fit vs. nested sampling / product-space.
      - Nested models (0PA ⊂ 0PA+dev at c=0): use Savage–Dickey density ratios.
      - Priors on the deviation coefficients (η-scaled, O(1–10)) drive the evidences; check
        sensitivity.
      - Cost: GPU LM + Fisher for each model is already there, so a Laplace mixture is cheap.
      Discussion: discussion_bayes_mixture.md (Claude + Neon + Sol2, round 1 done 2026-12-06).
      - [ ] First experiment (CPU, existing EMRI 0PA/REL4_1/TK4 fits+Fishers): Laplace BMA at
            rho in {20,30,50,100,rho_crit}; median r_BMA vs best/oracle/50:50 (Sol2: 50:50 0PA+TK4
            already gives 1.89 vs 1.69); N_eff; sign agreement; x3 prior sweep; rho_crit^BMA.
      Full plan (practice + two-band stacking): ideas/bayes_mixture_plan.md
      - [ ] Then IMRI (after TK4) and HYB4 (after its run); GPU IS/nested checks only if needed.
