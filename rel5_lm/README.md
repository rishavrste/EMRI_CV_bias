# rel5_lm — shared EMRI / IMRI code for the 0PA + REL5_1 LM study

One copy of the GPU optimisation, Fisher, summary and plotting code used by `EMRI_REL5_LM/` and `IMRI_REL5_LM/`.
The grid (EMRI or IMRI) is set by the `config.py` of the folder you run from; every script there is a four-line
entry point (`run_lm.py`, `fisher_at_best.py`, `make_summary.py`, `make_seeds.py`, `check_model.py`,
`make_plots.py`) that imports `_setup.py` (repo root on `sys.path`) and calls `main()` here. Batch scripts and
commands are therefore unchanged: `cd IMRI_REL5_LM && python run_lm.py --points 4`.

## The problem it solves

Signal: 1PA SuperKludge waveform. Template: 0PA + the REL5_1 deviation (flux.py on SuperKludge_r branch `PN_v_3`)

    X += eta · X_0PA(p, e) · (c_X v + K v^4),   v = p^-1/2,   X = pdot, edot, Omega_phi, Omega_r

14 fitted parameters: m1, m2, a, p0, e0, qS, phiS, Phi_phi0, Phi_r0 and c_p, c_e, c_Omphi, c_Omr, K. The best fit
of the template to the noise-free 1PA signal gives the systematic bias b = theta_best − theta_inj, compared with
the 0PA template's own bias through r = |b_0PA| / |b_REL5| (r > 1: REL5_1 lands closer to the injection).

## Modules (read in this order)

| module | what it holds |
|---|---|
| `model.py` | waveform (FastLISAResponse, 2nd-generation TDI A+E), noise-weighted inner product (DC bin dropped), SEF stable derivatives; `build_point` gives `make_h`, `residual`, `chi2r`, `derivs` at one grid point |
| `lm.py` | **the LM algorithm**: iterated Cutler–Vallisneri / Gauss–Newton step with Levenberg–Marquardt damping and Nielsen gain-ratio updates; optional Gaussian prior on the objective |
| `prior.py` | **the prior**: builds F from the data Fisher at the start (directions u1, w_m2, all5; width k), JSON record |
| `starts.py` | where a climb starts (seed, CPU free fit, free LM fit), the prior centres (CPU coefficients), the 0PA overlap a fit must beat |
| `run_lm.py` | the arms (full, ladder, reseed, prior arms), one rung = one LM climb at one observation time, JSON checkpointing |
| `cases.py` | fit cases for Fisher / summary / plots: an arm set of `config.CASES`, or "combined" (EMRI) |
| `fisher_at_best.py` | 14-parameter Fisher at each case's best fit (+ the prior F for a prior case), and again with steps doubled |
| `make_summary.py` | Fisher algebra (marginal σ, nD distance, critical SNR, 1D max bias), `results/summary{_case}.md` |
| `make_seeds.py` | CPU seeds: injected physical parameters + coefficients from the at-injection phase fit (`EMRI_v_3`) |
| `check_model.py` | GPU wiring check: GR limit, response, every coefficient slot reaches flux.py |
| `env.py` | SuperKludge_r branch guard, atomic JSON writes |
| `make_plots.py`, `plots/` | every plot and table (below) |

`config` (the grid folder's `config.py`) provides the paths, grid, parameter lists, arms (`ARMS`, `T_FULL`,
`LADDER`), prior settings (`PRIOR_WIDTH`, `PRIOR_DIRS`, `PRIOR_CENTRE`, `PRIOR_START`, `PRIOR_TEXT`), cases
(`CASES`, EMRI also `COMBINED_PRIOR`), plot text and the LM controls.

## The LM step (lm.py)

    G_ij = <d_i h | d_j h>,   g_i = <d_i h | s − h>,   chi2 = <s − h | s − h>
    with a prior:  G -> G + F,   g -> g − F (theta − mu),   Q = chi2 + (theta − mu)^T F (theta − mu)
    step:  (G + lam diag G) delta = g;   gain = (Q_old − Q_new) / predicted decrease
    gain > 0 : accept, lam *= max(1/3, 1 − (2 gain − 1)^3);   else lam *= 10 and retry (30 tries, one restart)

Stops on: overlap > 1 − 1e-10, relative decrease < 1e-9 (`rel_tol`), no accepted step (`lambda_exhausted`), or
1000 iterations. SEF's stable steps are re-scanned every 3 iterations. Physical parameters are clipped to a box.

## Plots (`make_plots.py`)

| command | output |
|---|---|
| `python make_plots.py [--case CASE]` | `plots{_case}/`: fit maps, r and σ tables, overall r, critical SNR, extra-dof diagnostics, violins, comparison table |
| `python make_plots.py --compare` | `plots_compare/`: the cases of `config.COMPARE_CASES` side by side (+ `compare_cases.md`) |
| `python make_plots.py --arms` | `plots/tables/prior_arms.md`: r and 1 − O of every arm case per point, from the fits alone |

Convention everywhere: r = |b_0PA| / |b_case|, r > 1 and blue = closer to the injection than 0PA. In the EMRI
"combined" case every REL5_1 panel tags each cell `prior_1` (outlined) or `free`.

## Checks done when this package was made (2026-11-15)

* IMRI: every summary and table regenerated with this code is identical to the one made by the old per-folder
  copy (numbers byte-identical; only header / case-label text changed).
* The prior built here equals the old `run_lm.build_prior` (F and mu) for both IMRI prior arms.
* GPU paths (`run_lm`, `fisher_at_best`, `check_model`) were moved, not rewritten; they import and parse arguments
  on the login node. A GPU smoke test (`batch_check.sh`) has not been run since the move.

## Added 2026-11-16 (LEAD7_CO study)

* `start_fisher.py` (GPU): data Fisher and gradient at the start of a prior arm -> `results/start_fisher/`.
* `prior_scan.py` (CPU): degenerate coefficient directions at the start and a linear scan of prior settings ->
  `results/prior_scan.md`.
* `prior.py` directions are general: `"all"`, `"u1"`, `"u2"`, … (j-th flattest mode), `"w_m2"`, `"w_a"`, … (the
  combination a physical parameter regresses on); any number of coefficients (`config.DEV_SLOTS`).
* The package also serves `EMRI_LEAD7_LM` / `IMRI_LEAD7_LM` (form set by their `config.py`).
