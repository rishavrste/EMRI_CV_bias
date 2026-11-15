# prior_1 — REL5_1 LM fits with a Gaussian prior on the coefficients, centred on the CPU free phase fit

EMRI grid, 1PA signal, 0PA + REL5_1 template (14 parameters), T = 2.5 yr, 2nd-generation TDI AE, SNR 20.
Run 2026-11-15, GPU jobs 718292 (these 9 points). Code: `run_lm.py --arm prior_1`, `batch_prior.sh`,
settings in `config.py` ("prior arm").

## Why

The free LM fits (`results/full/`) beat the 0PA overlap at all 25 points but left m2 (and at some points e0, or
m1/a/p0) further from the injection than 0PA: all five intrinsic r = |b_0PA| / |b_REL5| ≥ 1 at only 7/25 points.
At those points the LM coefficients drift to c_p ≈ +14…+29 (from the seed's ≈ 0), and that drift is what moves
m2. The CPU phase fits (`EMRI_v_3/phase_fit_v3.py`, REL5_1, "free" block) keep c_p ≈ 0 and, at 9 points, have all five
r ≥ 1 where the LM does not: idx2, 3, 6, 7, 8, 10, 13, 17, 20. The drift costs almost nothing in fit quality
(Δχ² ≤ 0.01 at SNR 20 in a linear check), so the data cannot tell the two coefficient sets apart.

## What

At those 9 points, one LM climb at T = 2.5 yr with a Gaussian prior on the five coefficients:

    objective   Q = chi2 + (c - mu)^T F (c - mu)
    start       the CPU free phase fit: its m1, m2, a, p0, e0, Phi_phi0, Phi_r0 and coefficients; qS, phiS injected
    centre mu   the CPU free-fit coefficients (= the start coefficients)
    F           Sigma_cc^-1 / k^2,  k = 0.1   ("all5": width 0.1 data sigma in every coefficient direction)
                Sigma_cc = coefficient block of the data Fisher inverse at the start (physical parameters
                marginalised); built once at the start and held fixed

The ladder (`prior_1_ladder`) runs only if the climb ends below the 0PA overlap; no point needed it.
The Fisher at these fits is `results/fisher_at_best_prior_1/` (data Fisher + F, used for sigma, bias/sigma and the
critical SNR), summary `results/summary_prior_1.md`.

## Result

All 9 above the 0PA overlap; 1 − O rises from ~1e-8 (free) to 2e-7 … 1.2e-5 (0PA: 5e-6 … 2e-4).
r = |b_0PA| / |b| (r > 1: closer to the injection than 0PA):

| point | a | e0 | min r free | min r prior_1 | 1 − O prior_1 |
|---|---|---|---|---|---|
| idx2 | 0.0 | 0.1 | 0.10 | 1.94 | 4.9e-6 |
| idx3 | +0.5 | 0.1 | 0.16 | 1.52 | 1.5e-6 |
| idx6 | −0.5 | 0.2 | 0.13 | 7.98 | 3.6e-6 |
| idx7 | 0.0 | 0.2 | 0.12 | 3.62 | 5.0e-6 |
| idx8 | +0.5 | 0.2 | 0.21 | 0.9994 (m2) | 1.2e-5 |
| idx10 | −0.9 | 0.3 | 0.23 | 2.01 | 1.2e-6 |
| idx13 | +0.5 | 0.3 | 0.28 | 2.17 | 2.7e-6 |
| idx17 | 0.0 | 0.4 | 0.30 | 2.44 | 1.4e-6 |
| idx20 | −0.9 | 0.5 | 0.48 | 2.10 | 2.4e-7 |

Coefficients stay on the CPU solution (c_p −0.4 … +2.4). With these 9 and the free fit elsewhere ("combined" case
in the plots), all five r ≥ 1 at 15/25 points (free alone: 7/25).

## Not in this folder

`../prior_1_other_points/`: the same arm at idx0, 1, 12, 14, started for comparison and cancelled
(idx0, idx12 finished, idx1 and idx14 stopped mid-climb, marked "running"). The CPU fit is worse than the LM there,
so the prior moves those points the wrong way (idx12: m2 r 1.55 → 0.49); they are not used anywhere.
The arm was first called "prior_all5"; the JSONs now say "prior_1" and keep the old name in "arm_renamed_from".
