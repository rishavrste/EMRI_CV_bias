# PN_power_dev — checks of the power-law PN deviation before EMRI_1PA_PN_POWER_DEV

The power-law PN deviation (SuperKludge_r branch `PN_power_deviation`):

    pdot += q C_p (1-e^2)^1.5 (8 + 7 e^2) / p^3.5 · (p/10)^n_p
    edot += q e C_e (1-e^2)^1.5 (304 + 121 e^2) / p^4.5 · (p/10)^n_e        q = m1 m2 / (m1 + m2)^2
    additional_args = [chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included, C_p, C_e, n_p, n_e]

| file | what |
|---|---|
| `check_power_deviation.py` | CPU consistency checks of the rates against the old model (`flux_head_reference.py`, a copy of the committed hybrid flux.py) |
| `check_waveform_wiring.py`, `batch_check_wiring.sh` | waveform check through the real response and SEF: n = 0 equals the old slots, n changes the waveform only when C ≠ 0, SEF derivatives vs finite differences |
| `estimate_power_gain.py` | phase-only estimate (no noise weighting) of what n_p, n_e add at the existing PN best fits |
| `logs/` | outputs of the above |

The full fits with this deviation are in `../EMRI_1PA_PN_POWER_DEV`.
