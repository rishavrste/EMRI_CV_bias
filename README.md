# EMRI_CV_bias, branch HYB4

Cutler–Vallisneri systematic bias for LISA EMRIs and IMRIs. A noise-free **1PA** SuperKludge signal is fitted with a
**0PA** template that carries the 4-parameter **HYB4** deviation. The offset between the best fit and the injection is
the bias, and it is compared with the plain 0PA fit through

    r_i = |b_0PA,i| / |b_HYB4,i|,   i = m1, m2, a, p0, e0     (r > 1: HYB4 lands closer to the injection)

summarised by the median over the five parameters and then over the grid points.

## The HYB4 deviation

With v = p^-1/2, η = m1 m2/(m1+m2)², X_0PA the template's own 0PA rate, v* = 0.35 (fixed) and
F5 = v cos(β) + (v⁵ / v*⁴) sin(β):

    pdot      += η pdot_0PA      * c_p F5
    edot      += η edot_0PA      * c_e F5
    Omega_phi += η Omega_phi_0PA * [c_Om v cos(β) + c_p (v⁵ / v*⁴) sin(β)]
    Omega_r   += η Omega_r_0PA   * [c_Om v cos(β) + c_p (v⁵ / v*⁴) sin(β)]

Four free coefficients (c_p, c_e, c_Om, beta) are passed as `additional_args[5:9]`. Setting c_p = c_e = c_Om = 0 (for
any beta) gives plain 0PA. `hyb4/deviation.py` installs the form into few's `SuperKludgeFlux` when a grid's `config.py`
is imported; SuperKludge_r's `flux.py` is not edited. The override reuses flux.py's 0PA and 1PA rates, so SuperKludge_r
must stay on the branch in `config.SUPERKLUDGE_BRANCH` (`1PA_rel_4`) and its `flux.py` must not change while jobs run.

## What happens to one grid point

`run_point.py --points p` takes a point from the injection to its best fit:

1. **CPU seed** (`hyb4/seeds.py`), made only if `results/seeds/seed_idx{p}.json` is not there yet:
   - a rate fit along the injected 1PA track: scans β over `[-π/2, π/2]` (181 points), solves weighted least squares for
     the three linear amplitudes (c_p, c_e, c_Om) at each β, and keeps the β with the smallest maximum rate remainder;
   - a phase fit of all four coefficients (c_p, c_e, c_Om, beta) to the 1PA orbital phases, with the physical parameters
     at the injection;
   - with `SEED_FREE_FIT = True` (both grids), the same phase fit with m1, m2, a, p0, e0 and the two phases free as well
     (11 parameters total).
2. **GPU LM** (`hyb4/lm.py`), an iterated Cutler–Vallisneri step with Levenberg–Marquardt damping on the TDI2 A, E
   waveform (SNR 20), with StableEMRIFisher derivatives. It climbs at `T_FULL`; if that ends below the 0PA best-fit
   overlap, it re-climbs along the observation-time ladder `LADDER`.

After all points, `fisher_at_best.py` computes the 13-parameter Fisher at every best fit and `make_summary.py` writes
`results/summary.md`: fits, the r table (per point, by spin, by parameter), Fisher conditioning and the critical SNR.

## Layout

| path | what it holds |
|---|---|
| `hyb4/deviation.py` | the HYB4 form, fixed-β basis, and the `SuperKludgeFlux` override |
| `hyb4/seeds.py` | CPU seed of one point (β-scanned rate fit, 4-parameter phase fit, 11-parameter free phase fit) |
| `hyb4/model.py` | signal, template, noise-weighted inner product (TDI2 A, E) and StableEMRIFisher derivatives |
| `hyb4/lm.py` | the damped LM climb |
| `hyb4/run_point.py` | seed + LM of one point (full arm, then the T ladder if needed) |
| `hyb4/fisher_at_best.py` | 13-parameter Fisher at each best fit (and with SEF steps doubled) |
| `hyb4/make_summary.py` | fits, r table, conditioning, critical SNR -> `results/summary.md` |
| `hyb4/check_model.py` | GPU check of the waveform path before the runs |
| `hyb4/env.py` | SuperKludge_r branch guard, atomic JSON writes |
| `EMRI_HYB4/`, `IMRI_HYB4/` | per-grid `config.py`, entry scripts, PBS scripts, `baseline/` (0PA best fits and Fishers), `results/`, `logs/` |

Grids (SK_files): EMRI m1 = 1e6, m2 = 10, T = 2.5 yr; IMRI m2 = 1e3, T = 1 yr. 25 points each,
a ∈ {−0.9, −0.5, 0, 0.5, 0.9} × e0 ∈ {0.1 … 0.5}, idx = e0_index·5 + a_index.

The two grid folders differ only in `config.py` (the grid name, `T_FULL` and `LADDER`) and PBS job names in the batch
scripts.

## Running on Hopper (from `EMRI_HYB4/` or `IMRI_HYB4/`)

PBS jobs use `-P CFP05-CF-131`, singularity `cuda_12.4.1-cudnn-devel-u22.04.sif`, and `cd $PBS_O_WORKDIR`:

```bash
qsub -N emri_hyb4_check -o logs/pbs_check.out -e logs/pbs_check.err batch_check.sh
qsub -N emri_hyb4_a -W depend=afterok:<check> -v POINTS=0:1:2:3:4 -o logs/pbs_lm_a.out -e logs/pbs_lm_a.err batch_lm.sh
...                                                   # b–e for points 5–24
qsub -N emri_hyb4_fisher -W depend=afterok:<lm a>:<lm b>:... -o logs/pbs_fisher.out -e logs/pbs_fisher.err batch_fisher.sh
```

(Use `imri_hyb4_*` job names when running from `IMRI_HYB4/`.)

The check job exits non-zero on any failure, so the LM jobs behind it never start. Seeds can also be made beforehand
on a CPU with `python run_point.py --points 0 1 ... --seed-only`.

Outputs: `results/seeds/seed_idx{p}.json`, `results/{full,ladder}/lm_idx{p}.json` (rewritten after every accepted
step), `results/fisher_at_best/fisher_idx{p}.json`, `results/summary.md`.

## Environment

Python 3.12 venv `/home/svu/e1583490/bias_inference_emri/.venv`:

- few from SuperKludge_r (editable, branch `1PA_rel_4`, CPU and CUDA 12 backends)
- StableEMRIFisher at `c102457` with two local edits: no detector-frame m1/m2 chain-rule term (it double counted the
  mass dependence of the distance scaling; upstream `8a4e992`), and the `fastemriwaveforms` dependency commented out
- numpy 2.4.3, scipy 1.17.1, cupy-cuda12x 13.6.0, fastlisaresponse(-cuda12x) 1.1.17,
  lisaanalysistools(-cuda12x) 1.2.8, gpubackendtools 0.0.18
- `overlap.py` from SK_files (`/scratch/e1583490/SK_files`): the grid, LISA response and inner product
