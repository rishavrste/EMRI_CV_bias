# EMRI_CV_bias, branch TK4

Cutler–Vallisneri systematic bias for LISA EMRIs and IMRIs: a noise-free **1PA** SuperKludge signal is fitted with a
**0PA** template that carries the 4-parameter **TK4** flux/frequency deviation. The offset between the best fit and
the injection is the bias; it is compared with the plain 0PA fit through

    r_i = |b_0PA,i| / |b_TK4,i|,   i = m1, m2, a, p0, e0      (r > 1: TK4 lands closer to the injection)

summarised by the median over the five parameters and over the grid points.

## The TK4 deviation

For X = pdot, edot, Ω_φ, Ω_r, with v = p^-1/2, η = m1 m2/(m1+m2)² and X_0PA the template's own 0PA rate:

    X += η X_0PA (c_X v + K v⁴),     c_Ωφ = c_Ωr = c_Om

Four free coefficients (c_p, c_e, c_Om, K), passed as `additional_args[5:9]`. All zero is plain 0PA.
`tk4/deviation.py` installs it into few's `SuperKludgeFlux` when a grid's `config.py` is imported; SuperKludge_r's
`flux.py` is not edited. The override reuses flux.py's 0PA and 1PA rates, so SuperKludge_r must stay on the branch in
`config.SUPERKLUDGE_BRANCH` (`1PA_rel_4`), and its `flux.py` must not change while jobs run.

## Layout

| path | what it holds |
|---|---|
| `tk4/deviation.py` | the TK4 form and the `SuperKludgeFlux` override |
| `tk4/seeds.py` | **CPU** seeds: rate fit along the injected 1PA track, then a phase fit of the coefficients at the injection |
| `tk4/model.py` | signal, template, noise-weighted inner product (TDI2 A, E) and StableEMRIFisher derivatives |
| `tk4/lm.py` | the **GPU** optimiser: iterated Cutler–Vallisneri step with Levenberg–Marquardt damping |
| `tk4/run_lm.py` | one LM climb per point: `full` at T_FULL, then the T `ladder` if `full` ends below the 0PA overlap |
| `tk4/starts.py` | the seed a climb starts from and the 0PA overlap it must beat |
| `tk4/fisher_at_best.py` | 13-parameter Fisher at each best fit (and with SEF steps doubled) |
| `tk4/make_summary.py` | fits, r table, conditioning, critical SNR -> `results/summary.md` |
| `tk4/check_model.py` | GPU check of the waveform path before the runs |
| `tk4/env.py` | SuperKludge_r branch guard, atomic JSON writes |
| `EMRI_TK4/`, `IMRI_TK4/` | per-grid `config.py`, entry scripts, PBS batch scripts, `baseline/` (0PA best fits and Fishers), `results/`, `logs/` |

Grids (SK_files): EMRI m1 = 1e6, m2 = 10, T = 2.5 yr; IMRI m2 = 1e3, T = 1 yr. 25 points each,
a ∈ {−0.9, −0.5, 0, 0.5, 0.9} × e0 ∈ {0.1 … 0.5}, idx = e0_index·5 + a_index, signal SNR 20.

## Running (from `EMRI_TK4/` or `IMRI_TK4/`)

```bash
python make_seeds.py                         # CPU, login node: results/seeds/seed_idx{p}.json
qsub -N emri_tk4_check -o logs/pbs_check.out -e logs/pbs_check.err batch_check.sh
qsub -N emri_tk4_a -W depend=afterok:<check> -v POINTS=0:1:2:3:4 -o logs/pbs_lm_a.out -e logs/pbs_lm_a.err batch_lm.sh
...                                          # four more LM jobs for points 5–24
qsub -N emri_tk4_fisher -W depend=afterok:<lm jobs> -o logs/pbs_fisher.out -e logs/pbs_fisher.err batch_fisher.sh
```

Outputs: `results/{full,ladder}/lm_idx{p}.json` (best fits, rewritten after every accepted step),
`results/fisher_at_best/fisher_idx{p}.json`, `results/summary.md`.

Python: `/home/svu/e1583490/bias_inference_emri/.venv/bin/python`.
