# src — first-generation CV bias code (Gauss–CV hybrid climbs, 1st-generation TDI)

Source code only. The outputs of these runs (results, logs, batch scripts, test notebooks) are in `../src_runs/`.

| path | what |
|---|---|
| `run_analysis.py`, `params.py`, `misc.py` | the original single-source Cutler–Vallisneri bias estimate (linear-signal approximation, Cutler & Vallisneri 2007 Eq. 29); `params.cfg` sets the case |
| `gauss_cv_hybrid.py` | the hybrid climb: LM-damped CV iteration from the 1PA truth, a Nelder–Mead escape when it stalls, repeated |
| `EMRI/` | EMRI runs of the hybrid climb: 0PA, PN deviation (C_p, C_e), simple deviation (multiplicative Edot/Ldot), simple_pe, over the grid and "diverse" points (`EMRI/README.md`) |
| `IMRI/` | the same for IMRI, plus the tails, the dt = 5 s reruns, reseeds / reclimbs, SNR checks and `make_results_combined.py`, which writes `../src_runs/IMRI/results_combined.txt` (`IMRI/README.md`) |
| `emri_cv_bias.egg-info/` | package metadata of the `emri-cv-bias` project (`../pyproject.toml`); tracked in git, left as is |

These runs use 1st-generation TDI (A, E, T) and the SuperKludge_r `hybrid` / `dev_a_pe` branches. Their best fits
(`src_runs/EMRI/results_compiled.txt`, `src_runs/IMRI/results_combined.txt`) are read by `Fisher_results/` and were
the starting points of `EMRI_1PA_PN_DEV` (which redoes the EMRI fits in the 2nd-generation TDI setup).
