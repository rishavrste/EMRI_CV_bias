# Code review guide: CPU optimisation, LM, LM with prior

Three code paths produce every REL5_1 number. For each: the equations, then the functions in reading order
(`file:line`), the inputs and outputs, and the settings used. Grid settings live in `EMRI_REL5_LM/config.py` and
`IMRI_REL5_LM/config.py`; the GPU code is the shared package `rel5_lm/`.

---

## A. CPU optimisation — phase-fit proxy (`EMRI_v_3/`)

**What it computes.** For one grid point and one deviation form, fit the template's *trajectory phases* to the 1PA
ones. No waveform, no detector, no noise weighting: a fast ranking of forms and a source of starting coefficients.

    r(theta, c) = [ Phi_phi^1PA(t_i) − Phi_phi(t_i; theta, c),  Phi_r^1PA(t_i) − Phi_r(t_i; theta, c) ],  i = 1..400
    t_i uniform on [0, 0.99 · t_plunge(1PA)];   minimise |r|^2 with scipy least_squares (trf, x_scale = jac)

| step | where | note |
|---|---|---|
| form definitions: X += eta · S_X · Σ_k c_k g_kX(v) | `forms_v3.py:152` `make_forms`, helpers `unit` / `channels` / `every` (`:132`–`:142`) | REL5_1 = `[unit(k, v) for k in 0..3] + [every(v^4)]` |
| design matrix g_kX(v) | `forms_v3.py:186` `design` | |
| expected coefficients (rate fit along the 1PA track) | `forms_v3.py:194` `fit`, `phase_fit_v3.py:163` `expected_coeffs` | the stage-1 seed |
| the deviation inside the ODE | `phase_fit_v3.py:39` `slot_flux` → `modify_rhs` (`:51`) | switches flux.py's own deviation off and adds the form's; extra coefficients via `SlotFlux.EXTRA` |
| residual | `phase_fit_v3.py:68` `Problem`, `residual` (`:96`) | a trajectory that plunges early returns 1e3 everywhere |
| the fit | `phase_fit_v3.py:124` `fit` | `free_phys=False`: coefficients only; `True`: + m1, m2, a, p0, e0, Φ_φ0, Φ_r0 |
| two stages | `phase_fit_v3.py:172` `run` | at_injection (physics fixed) → free (seeded from it) |
| output | `results/phase_fit_{grid}_idx{p}_{form}.json` | blocks `at_injection`, `free`: coeffs, theta, shift, rms |

Points to check: relative finite-difference steps `STEP` (`phase_fit_v3.py:33`), `MAX_NFEV` 60 × (n + 1);
xtol = 1e-12 still lets it stop at local minima (see `EMRI_v_3/README.md`). The CPU prior variant is
`prior_fit_v3.py`: residual rows L (c − μ) appended (`:85`), L from J^T J at the injection (`:35`, `:51`).

**Used downstream:** `at_injection` coefficients → GPU seeds (`rel5_lm/make_seeds.py`) and the prior_2 centre;
`free` block → prior_1 start and centre (`rel5_lm/starts.py:34`, `:43`).

---

## B. GPU LM (`rel5_lm/model.py`, `rel5_lm/lm.py`, `rel5_lm/run_lm.py`)

**What it computes.** The maximum-likelihood point of the 0PA + REL5_1 template against the noise-free 1PA signal,
in all 14 parameters, with the full LISA response and noise-weighted inner product.

    <a|b> = 4 Re Σ_{A,E} Σ_f a~(f) b~*(f) / S(f)       (DC bin dropped)
    chi2 = <s − h | s − h>,  G_ij = <d_i h | d_j h>,  g_i = <d_i h | s − h>      (d_i h from StableEMRIFisher)
    damped Gauss–Newton step:  (G + λ diag G) δ = g
    accept if gain = (chi2_old − chi2_new) / (δ·(g + λ diag G δ)) > 0, then λ *= max(1/3, 1 − (2 gain − 1)^3);
    else λ *= 10 (≤ 30 tries, one restart from λ0 = 1e-6)

| step | where | note |
|---|---|---|
| response, inner product, SEF for one T | `model.py:47` `build_grid` | 2nd-gen TDI A+E, `config.GEN` ("rishav") |
| signal, template, residual, derivatives at a point | `model.py:77` `build_point` | deviation coefficients are SEF `add_param_args` in additional_args order (`:113`) |
| absolute SEF step grids near zero | `model.py:70` `step_grids` | a, coefficients with \|value\| < `NEAR_ZERO` |
| G and g | `lm.py:43` `fisher_and_gradient` | |
| one damped step | `lm.py:81` `lm_step` | Nielsen update; physical box `lm.py:21` |
| the climb | `lm.py:113` `lm_climb` | re-scan SEF steps every 3 iterations; stops: overlap target, rel_tol 1e-9, λ exhausted, 1000 its |
| one rung (one T) | `run_lm.py:57` `run_rung` | JSON checkpoint after every accepted step (`running: true`) |
| arms | `run_lm.py:99` `climb_arm` (rungs), `:118` `climb_with_fallback` (ladder if below the 0PA overlap) | `full` from the seed (`starts.py:26`) |
| output | `results/{arm}/lm_idx{p}.json` | `theta_final`, `final_eval`, `sigma_final`, `history` (every iteration) |

Then `fisher_at_best.py` (Fisher at the best fit, steps doubled as a check) and `make_summary.py` (σ, nD distance,
ρ_crit, 1D max bias over the intrinsic five — the coefficients are never in the 1D max).

---

## C. GPU LM with a prior (`rel5_lm/prior.py`, `rel5_lm/run_lm.py`, `rel5_lm/lm.py`)

**What changes.** The objective gets a Gaussian term on the five coefficients:

    Q = chi2 + (θ − μ)^T F (θ − μ),   F non-zero only in the coefficient block
    in each step:  G → G + F,   g → g − F (θ − μ);   gain ratio and rel_tol use Q

**How F is built** (once per arm, at the start θ0, then held fixed for every rung):

    Σ = G(θ0)^-1 (Jacobi-rescaled),  Σ_cc = its coefficient block (physical parameters marginalised)
    "all5":       F_cc = Σ_cc^-1 / k^2                          width k data-σ in every coefficient direction
    rank-1 "v":   F_cc += v v^T / (k^2 v^T Σ_cc v)              v = u1 (flattest direction) or w_m2 = Σ_cc^-1 Σ_c,m2
    μ = θ0 with its coefficients replaced by the centre μ_c

| step | where | note |
|---|---|---|
| prior settings of an arm | `config.PRIOR_WIDTH`, `PRIOR_DIRS`, `PRIOR_CENTRE`, `PRIOR_START` | EMRI prior_1: k 0.1, all5, centre CPU free, start CPU free; prior_2: k 0.3, all5, centre CPU at-injection, start free LM fit |
| start and centre | `starts.py:61` `prior_start`, `:43` `cpu_coeffs` | |
| F from G | `prior.py:66` `prior_from_fisher` → `:51` `coefficient_prior`, `:42` `directions` | pure numpy, testable without a GPU |
| G at the start | `prior.py:83` `build_prior` | one SEF derivative call |
| prior in the objective | `lm.py:65` `prior_penalty`, `:73` `with_prior`, `lm_climb` `objective` (`:125`) | |
| the arm | `run_lm.py:36` `make_prior`, `:134` `prior_point` | `<arm>_ladder` if the climb ends below the 0PA overlap |
| stored | `results/{arm}/lm_idx{p}.json` → `prior` (F, μ, u, directions, G_start, drift check) | `fisher_at_best.py` adds F to the data Fisher for σ and ρ_crit |

Points to check: F is built from G at the *start*, not at the optimum; the centre μ_c of prior_2 comes from a fit
with the physical parameters at the injection (an injection-informed bound, `RESULTS.md` §4.5); with k = 0.1 the
prior allows only 0.1 σ of coefficient movement in any direction, so the fit is close to "coefficients fixed".

## Tests you can run on the login node

    cd IMRI_REL5_LM && python make_summary.py && python make_plots.py --arms          # CPU, minutes
    python -c "import _setup, numpy as np; from rel5_lm import prior; ..."            # prior_from_fisher on any G
The GPU paths run with `batch_check.sh` (wiring), `batch_lm.sh`, `batch_prior.sh`, `batch_fisher.sh`.
