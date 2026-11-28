# EMRI_CV_bias

Cutler–Vallisneri (systematic) bias in LISA parameter estimation of EMRIs and IMRIs. A noise-free **1PA**
SuperKludge signal is fitted with the **0PA** (adiabatic) template, alone or with a few **deviation** parameters
added to the orbital evolution; the offset of the best fit from the injection is the bias. The current goal: a
deviation with ≲ 5 coefficients whose best fit lands *closer* to the injection than 0PA in every intrinsic
parameter (r = |b_0PA| / |b| ≥ 1 for m1, m2, a, p0, e0).

* **Results across all studies: [RESULTS.md](RESULTS.md).**
* **How to read the optimisation code (CPU proxy, LM, LM + prior): [CODE_REVIEW.md](CODE_REVIEW.md).**
* Problem statement and every deviation tried up to 2026-11-12: [DEVIATION_PROBLEM.md](DEVIATION_PROBLEM.md).
* Onboarding notes for an agent session (pipeline, branch traps): [AGENTS.md](AGENTS.md).

## Repository map

Folders stay where they were created; each has a README. Listed roughly in the order the work was done.

| folder | what | status |
|---|---|---|
| [`src/`](src/README.md) | first-generation code: hybrid CV + Nelder–Mead climbs, 1st-gen TDI (A, E, T), PN and "simple" deviations, EMRI and IMRI grids | finished; code only |
| [`src_runs/`](src_runs/README.md) | outputs of the `src/` runs (results, logs, batch scripts, notebooks) | data |
| [`Fisher_results/`](Fisher_results/README.md) | Fisher-based bias / critical SNR for every `src/` best fit | finished |
| [`EMRI_1PA_PN_DEV/`](EMRI_1PA_PN_DEV/README.md) | the EMRI fits redone in the 2nd-gen TDI A+E "rishav" setup, DC bin dropped: 0PA and 0PA + PN (C_p, C_e) — **the 0PA / PN reference for everything after** | finished |
| [`spin_check/`](spin_check/README.md) | idx22 at small spins: 0PA vs PN critical SNR | finished |
| [`PN_power_dev/`](PN_power_dev/README.md), [`EMRI_1PA_PN_POWER_DEV/`](EMRI_1PA_PN_POWER_DEV/README.md) | PN deviation × (p/10)^n: wiring checks, then fits | finished |
| [`EMRI_1PA_PN_ADD_DEV/`](EMRI_1PA_PN_ADD_DEV/README.md) | PN + environmental power law on the vacuum rates | finished |
| [`EMRI_1PA_freq/`](EMRI_1PA_freq/README.md) | PN with a C_p-driven frequency term | finished |
| [`consistency_check/`](consistency_check/README.md) | why the PN + frequency deviation does not lower the absolute bias | finished |
| [`check_models/`](check_models/README.md) | CPU search for a better deviation (rate fits, SVD basis, PN orders) | finished |
| [`EMRI_v_3/`](EMRI_v_3/README.md) | **CPU phase-fit proxy** for many deviation forms (REL5_1, LEAD7_CO, ...); CPU seeds and prior centres | active |
| [`rel5_lm/`](rel5_lm/README.md) | **shared GPU code** of the REL5_1 study: LM, prior, Fisher, summary, plots | active |
| [`EMRI_REL5_LM/`](EMRI_REL5_LM/README.md) | 0PA + REL5_1 on the EMRI grid: free fits, prior_1, prior_2, Fisher, critical SNR | active |
| [`IMRI_REL5_LM/`](IMRI_REL5_LM/README.md) | 0PA + REL5_1 on the IMRI grid: free fits, ladder, prior, prior_2, Fisher | active |
| [`EMRI_LEAD7_LM/`](EMRI_LEAD7_LM/README.md), [`IMRI_LEAD7_LM/`](IMRI_LEAD7_LM/README.md) | 0PA + LEAD7_CO (leading shape, v^3 coefficient per rate; SuperKludge_r branch `LEAD7_CO`): prior LM fits at all 25 points per grid (held until the 25-point prior scan is read) | active |
| `environmental_tests/`, `environemen_2_eccen/`, `harder_environmental/` | environmental-effect studies | not part of this reorganisation |
| [`EMRI_SVD_RUN/`](EMRI_SVD_RUN/README.md) | deviation forms from an SVD of the SK 1PA (assumes the extra physics is known; not used): basis, rate and dephasing tests, check | finished |

Top-level files: `main.py` / `pyproject.toml` (package stub of the `emri-cv-bias` project), `lm_markdown.md` (the LM
equations as first written down), `IMRI_tail_combined.txt` (compiled IMRI-tail results of the `src/` runs).

## Common setup and conventions

| item | value |
|---|---|
| waveform | SuperKludge (`few`, editable install of `packages_to_install/SuperKludge_r`); **the branch decides the deviation** — `PN_v_3` for REL5_1, `PN_power_deviation`, `hybrid`, `dev_a_pe` for the older ones. Every GPU script checks it. |
| grids | SK_files (`/scratch/e1583490/SK_files`, `overlap.py`): 25 points, idx = 5·e0_index + a_index, a ∈ {−0.9, −0.5, 0, +0.5, +0.9}, e0 ∈ {0.1 … 0.5}. EMRI: m1 1e6, m2 10, T 2.5 yr. IMRI: m1 1e6, m2 1e3, T 1 yr. dt = 10 s |
| detector | 2nd-generation TDI A + E (FastLISAResponse), "rishav" setup, **DC frequency bin dropped in every fit**, signal SNR 20 |
| optimiser | damped Levenberg–Marquardt = iterated CV step, StableEMRIFisher stable derivatives |
| bias ratio | **r = \|b_0PA\| / \|b_template\|, r > 1 = closer to the injection than 0PA** (blue in every map) |
| critical SNR | ρ_crit = 20 D_CL / D, D² = bᵀ Σ_S⁻¹ b over the intrinsic m1, m2, a, p0, e0 (everything else marginalised); 1D: 20 z_CL / max \|b_i\|/σ_i. Deviation coefficients are never in the 1D max |
| Python | `/home/svu/e1583490/bias_inference_emri/.venv/bin/python`; GPU jobs run in the CUDA 12.4 singularity image (see any `batch_*.sh`) |
| PBS | project CFP05-CF-131 |
