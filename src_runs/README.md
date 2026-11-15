# src_runs — outputs of the `src/` runs (moved out of `src/` on 2026-11-15, nothing deleted)

| path | what |
|---|---|
| `EMRI/` | EMRI results: `results_emri_*.json` per run, `results_compiled.txt` (the compiled best fits, read by `Fisher_results/parse_results.py`), `.bak` copies |
| `IMRI/` | IMRI results: `results_imri_*.json`, `results_combined.txt` (+ `.bak`), `results_dt5.txt`, `results_diverse2.txt`, `imri_results_diverse.txt`, `snr_*.json`, `_best_dt5.json` |
| `logs/`, `logs/EMRI/`, `logs/IMRI/` | run logs and PBS `.output` / `.error` files (`pn_repo_root.log`: a failed one-line run log that sat at the repo root) |
| `batch/` | the PBS scripts of these finished runs (archived; their output paths now point here) |
| `notebooks/` | exploratory / test notebooks of the hybrid climb |

The scripts in `src/EMRI` and `src/IMRI` read and write `src_runs/<grid>/` through their `DATA_DIR`.
