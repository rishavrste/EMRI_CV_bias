# EMRI_v_3 — CPU phase-fit proxy for deviation forms (no waveform, no noise weighting)

Cheap CPU screen used to design and seed the GPU fits in `EMRI_REL5_LM` and `IMRI_REL5_LM`. It compares
**trajectory phases only** (Φ_φ, Φ_r), so it ranks deviation forms and gives starting coefficients; it is not a
Fisher or a likelihood. Needs SuperKludge_r on branch `PN_v_3` (checked at start, `forms_v3.branch_check()`).
`flux.py` on `PN_v_3` is never edited from here: every form other than REL5_1 is applied by subclassing the flux
(`phase_fit_v3.slot_flux`), so running GPU jobs are not affected.

## 1. The deviation forms (`forms_v3.py`)

Every form is linear in its coefficients x_k and adds to the four rates X = pdot, edot, Ω_φ, Ω_r:

    X += eta · S_X(p, e) · Σ_k x_k g_kX(v),     v = p^-1/2,   eta = m1 m2 / (m1 + m2)^2

S_X is either the template's own 0PA rate ("0pa", relative forms) or the leading 1PA shape ("lead").

| form | n | shape g | note |
|---|---|---|---|
| B | 4 | C_X | leading amplitudes only (reference) |
| V3 | 5 | C_X + K3 v^3 | option 2 |
| REL5_0 | 5 | c_X + K v^3 | option 1 as first written |
| **REL5_1** | 5 | **c_X v + K v^4** | **the form used on the GPU** (flux.py on PN_v_3) |
| REL8_1 | 8 | c_X v + k_X v^4 | one v^4 slope per rate |
| REL5_1S / REL5_1S2 | 5 | c_X (v − v0) + K v^4 (/ K (v^4 − v0^4)) | shifted so c_X cannot rescale the mass ratio |
| REL5_3 | 5 | shared c_Ω, k3 v^3 in both Ω | |
| REL6 | 6 | REL5_1 + k3 v^3 in both Ω | |
| REL5_2v | 5 | as REL5_3, k3 in Ω_φ only | |
| REL5_4_new | 5 | c_p v + K_F v^4, c_e v + K_F v^4, c_Ω v + K_Ω v^4 | one v^4 for the fluxes, one for the frequencies |
| LEAD5_3 / LEAD6_3 / LEAD8_3 | 5 / 6 / 8 | lead shape: C + D_X v^3 / (C_F, C_Ω) + D_X v^3 / C_X + D_X v^3 | leading shape with a relative-v^3 coefficient per rate (a = +0.9 study, 2026-11-16) |
| SVDf{f}_{K} | K | Σ_j C_j b_jX(v) | option 3, SVD basis of perturbed SK 1PA cubics |

Forms with more than five coefficients pass the extras through `SlotFlux.EXTRA` (flux.py has five slots).

## 2. Scripts

| file | what it does | output |
|---|---|---|
| `forms_v3.py` | form definitions; `--rates`: expected coefficients from a weighted linear fit to the 1PA rates along every grid track; `--dephase`: one trajectory per form at the injection | `results/rates.json`, `results/dephase_{grid}_idx{p}.json` |
| `check_v3_wiring.py` | flux.py on PN_v_3 = REL5_1 (rates, GR limit, trajectory equality, 0PA shape, SVD basis) | `logs/check_v3_wiring.log` |
| `phase_fit_v3.py` | **the CPU optimisation** (below) for one form at one point | `results/phase_fit_{grid}_idx{p}_{form}.json` |
| `prior_fit_v3.py` | the free fit of `phase_fit_v3.py` with a Gaussian prior on the coefficients | `results/prior_fit_{grid}_idx{p}_REL5_1_{dirs}_k{k}.json` |
| `batch_v3.sh`, `batch_phase_fit_v3.sh`, `batch_prior_fit_v3.sh` | PBS wrappers (CPU work on a GPU node, one process per point/form) | `logs/` |

### The CPU optimisation (`phase_fit_v3.py`)

Residual: r = [Φ_φ^1PA − Φ_φ, Φ_r^1PA − Φ_r] at N_T = 400 times up to 0.99 of the signal's end, against the 1PA
trajectory at the injection. `scipy.optimize.least_squares` (trf, x_scale = jac), two stages per point:

1. **at_injection** — m1, m2, a, p0, e0, phases held at the injection; only the coefficients fitted, seeded from
   the rate fit (`forms_v3.fit`). These are the "at-injection coefficients"; they seed the GPU LM (`seeds.json`).
2. **free** — coefficients + m1, m2, a, p0, e0, Φ_φ0, Φ_r0 fitted, seeded from stage 1. The parameter shifts are
   the bias proxy: r_CPU = |b_0PA (GPU LM)| / |shift|.

A trial trajectory that plunges before the last comparison time returns a constant 1e3 residual.
**Known limitation:** least_squares often stops on xtol after 20–110 evaluations at a local minimum (REL5_4_new,
which nests REL5_1, ended with a worse residual at 8 IMRI points).

`prior_fit_v3.py` adds rows L (c − μ) to the residual, L^T L = F, with F built from J^T J of the phase residual at
the injection (directions u1, w_m2 as in IMRI_REL5_LM, width k), centred on the at-injection coefficients.

## 3. What was run and what came out

| run | points | result |
|---|---|---|
| rates / dephase | all 50 tracks; EMRI 0, 4, 7, 19, IMRI 0, 4 | REL5_1 the best compact form; seeds for the GPU |
| REL5_1 free fits | EMRI 25, IMRI 25 | starts and prior centres for the LM; CPU beats the LM at EMRI idx2, 3, 6, 7, 8, 10, 13, 17, 20 |
| 0PA, B, REL5_1S | EMRI 7, IMRI 5 / 2 | REL5_1S matches the phases 3–9× better but moves the parameters more (dropped) |
| REL5_3, REL6, REL5_2v, REL8_1 | IMRI idx0, 3, 4, 8, 9, 14, 19, 24 | none fixes the a = +0.9 spin bias; REL8_1 lowers the a = +0.9 residual 3–10× but spin r stays 0.22–0.49 |
| REL5_4_new | IMRI 25 | all five r ≥ 1 at 11/25 (REL5_1: 15/25); worse residual than REL5_1 at 8 points = optimizer, not form |
| prior fits (u1, u1+w_m2; k = 1, 0.1, 0.01) | EMRI idx0, 4, 16, 19 | helps only idx16; no effect on the a = +0.9 spin (idx4) or p0 (idx19) |
| LEAD5_3, LEAD6_3, LEAD8_3 (jobs 720070, 720071) | EMRI and IMRI idx0, 3, 7, 12 + the a = +0.9 points 4, 9, 14, 19, 24 | all five r ≥ 1: LEAD8_3 **17/18** (fails IMRI idx9 spin, 0.72), REL5_1 10/18, LEAD6_3 10/18, LEAD5_3 8/18. IMRI a = +0.9: LEAD8_3 4/5, REL5_1 0/5. Only the 8-coefficient form helps; CPU proxy only, no GPU fit |

The REL5_1 CPU fits are read by `EMRI_REL5_LM` / `IMRI_REL5_LM` (`config.CPU_FIT`): prior_1 starts and centres on
the "free" block, prior_2 (EMRI) centres on the "at_injection" block.
