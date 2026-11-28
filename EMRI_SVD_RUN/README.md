# EMRI_SVD_RUN — deviation forms learned from the SuperKludge 1PA (SVD basis): not used, kept for reference

## Why it is not used

The basis is built from the SuperKludge 1PA functions themselves, so a template using it already knows the shape
of the correction it is meant to absorb. That makes the forms very good on SK 1PA signals (below) but says nothing
about a correction we do not know in advance, which is the point of the bias study. The study continues with forms
that assume only PN structure (`EMRI_v_3`, `EMRI_LEAD7_LM`, `IMRI_LEAD7_LM`).

## The basis

Every SK 1PA rate divided by its leading PN shape L_X is a cubic in v = p^-1/2. The construction
(`svd_forms.build_basis`, the same as `check_models/fit_forms.build_basis` for f = 0):

1. Training box: a in 23 values over [−0.99, 0.99], chi2 in 5 over [0, 1], e in 6 over [0.05, 0.5], v in 60 values
   for p from 31 down to 5.
2. One row per (a, chi2, e): the four ratios 1PA_X / L_X over the 60 v values side by side (240 columns).
3. Scale each rate's block to unit rms and take the SVD.
4. Refit each right singular vector, per rate, as a cubic in v and put the scale back: b_jX(v).
5. Deviation SVD_K: `X += eta · L_X(p, e) · Σ_{j=1..K} C_j b_jX(v)`, K free coefficients; the cubic table is fixed.

f > 0 asks how much the basis depends on knowing the 1PA exactly: each of the four PN-order terms of each rate is
multiplied by an independent U(1−f, 1+f), 4 random draws per (a, chi2, e), f = 0.2, 0.5, 1.0. Forms are named
`SVDf{f}_{K}`, K = 3–6.

Normalised singular values: f = 0: 1, 0.19, 0.093, 0.011, 0.009, 0.001 (cumulative energy 0.957, 0.992, 0.9998);
f = 0.2: 1, 0.196, 0.099, 0.062, 0.052, 0.019; f = 0.5: 1, 0.226, 0.151, 0.128, 0.117, 0.041;
f = 1.0: 1, 0.319, 0.287, 0.250, 0.139, 0.074.

## Results (job 713215, run from EMRI_v_3 before the split; same code)

Worst rate remainder per spin over all 50 tracks (relative rms of the 1PA rate left unexplained, max over the four
rates), with the PN-structure forms of `EMRI_v_3` for comparison:

| grid a | B | REL5_1 | REL8_1 | SVD f=0 K=4 | f=0 K=5 | f=0.5 K=5 | f=1.0 K=5 |
|---|---|---|---|---|---|---|---|
| EMRI −0.9 | 0.067 | 0.178 | 0.108 | 0.005 | 0.005 | 0.003 | 0.003 |
| EMRI 0 | 0.106 | 0.176 | 0.033 | 0.011 | 0.008 | 0.014 | 0.018 |
| EMRI +0.5 | 0.202 | 0.197 | 0.043 | 0.010 | 0.009 | 0.023 | 0.038 |
| EMRI +0.9 | 0.510 | 0.232 | 0.110 | 0.042 | 0.030 | 0.054 | 0.065 |
| IMRI −0.9 | 0.172 | 0.287 | 0.238 | 0.005 | 0.005 | 0.009 | 0.011 |
| IMRI +0.9 | 0.761 | 0.305 | 0.202 | 0.029 | 0.021 | 0.042 | 0.053 |

End dephasing at the injection (rad, Φ_φ, Φ_r) with the rate-fitted coefficients:

| form | EMRI idx0 a=−0.9 | EMRI idx7 a=0 | EMRI idx4 a=+0.9 | EMRI idx19 a=+0.9 | IMRI idx0 a=−0.9 | IMRI idx4 a=+0.9 |
|---|---|---|---|---|---|---|
| 0PA | +6.88, +3.32 | +8.71, +4.18 | +4.24, +3.01 | +4.99, +3.21 | +275, +93 | −299, −85 |
| SVD f=0 K=4 | +0.004, −0.002 | +0.056, −0.025 | +0.056, −0.075 | +0.075, −0.063 | −0.101, −0.024 | −5.04, −1.70 |
| SVD f=0 K=5 | +0.001, −0.000 | +0.014, −0.003 | +0.069, +0.039 | +0.103, +0.077 | −0.078, −0.004 | +2.59, +1.15 |
| SVD f=0.5 K=5 | −0.002, +0.002 | +0.038, −0.006 | +0.329, +0.188 | +0.250, +0.155 | −0.84, +0.11 | +21.3, +9.5 |
| SVD f=1.0 K=5 | −0.004, +0.003 | +0.056, −0.008 | +0.461, +0.245 | +0.364, +0.194 | −1.84, −0.00 | +28.4, +12.6 |

Reading: knowing the SK 1PA shapes exactly (f = 0) absorbs almost all of it with 4–5 coefficients, even at
a = +0.9; perturbing the PN-order terms by 50–100% (f = 0.5, 1.0) loses most of that advantage at a = +0.9. No
phase fit with free physical parameters (bias proxy) or GPU fit was made with these forms. The earlier
SVD_4-in-flux.py version (SuperKludge_r branch PN_freq_evol) is documented in `check_models/README.md` §5c–5d and
`DEVIATION_PROBLEM.md` §4.6–4.8.

## Files

| file | what |
|---|---|
| `svd_forms.py` | the basis (`build_basis`), the SVD forms, and the two tests of EMRI_v_3 for them: `--rates`, `--dephase` |
| `check_svd_basis.py` | f = 0 basis = check_models' basis; the stored singular values and coefficients are reproduced |
| `batch_svd.sh` | PBS wrapper for the rate fit (all tracks) and the dephasing test (6 points) |
| `results/rates_svd.json` | singular values and, per track, the coefficients and remainders of every SVD form |
| `results/dephase_svd_{grid}_idx{p}.json` | the dephasing test per form at EMRI idx0, 4, 7, 19 and IMRI idx0, 4 |
| `logs/check_svd_basis.log` | the latest check (3/3 pass) |

The results were split out of `EMRI_v_3/results/rates.json` and `dephase_*.json` (2026-11-16); the original logs of
job 713215 (`EMRI_v_3/logs/rates.log`, `dephase_*.log`) list all forms, SVD included.

## How to run and check

    cd EMRI_SVD_RUN
    python check_svd_basis.py                 # a minute on the login node: should print 3/3 pass
    qsub -N svd_forms -o logs/pbs_svd.out -e logs/pbs_svd.err batch_svd.sh      # rewrites results/

It uses `EMRI_v_3/forms_v3.py` (shapes, rate fit, trajectories) and `check_models/sk_orders.py` (the PN-order
terms of the SK 1PA functions), and needs SuperKludge_r on PN_v_3 or LEAD7_CO. The sign of an SVD vector is
arbitrary and can differ between machines; a flipped vector flips the sign of its coefficient and nothing else.
