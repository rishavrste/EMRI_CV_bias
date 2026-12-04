"""results/baseline_1pa.json: the 1PA reference, the SK_files LM 1PA-vs-2PA best fits re-scored in this stack (GPU).

The SK_files fits (data/recovered/lm, chi2 free) were made with the same overlap.py "rishav" setup. Here each one is
evaluated against the 2PA signal of config.py (flags, T_FULL, inner product), so its overlap is the floor a 1PA +
deviation fit must beat (run_lm.py, config.ACCEPT_FLOOR) and its offset from the injection is b_1PA for r.

    {"1pa": {point: {theta_inj, theta_final, final_eval, stored_overlap}}}       theta_* in config.FIT_PARAMS names

Run (GPU, from this folder):  python make_baseline.py > logs/make_baseline.log
"""
import json

import numpy as np

import _setup  # noqa: F401  (repo root on sys.path)
import config as C
from rel5_lm.env import write_json
from rel5_lm.model import add_args, waveform_AE


def grid_light(T, dt):
    """Response and inner product only (no SEF), on the GPU if there is one."""
    xp, use_gpu = C.ovl.load_backend()
    return dict(T=T, dt=dt, xp=xp, resp=C.ovl.build_response(T, dt, use_gpu, C.GEN),
                inner=C.ovl.make_inner(xp, dt, C.DROP_DC))


def theta_of(row):
    """FIT_PARAMS values of a COL-layout row; coefficients 0 (plain 1PA)."""
    return {n: (C.DEV_INJ[n] if n in C.DEV_INJ else float(row[C.COL[n]])) for n in C.FIT_PARAMS}


def score(Gd, sig_row, fit_row):
    """overlap, chi2 = <s-h|s-h>, lnL, rho_s, rho_h of the 1PA template at fit_row against the 2PA signal."""
    inner = Gd["inner"]
    s = waveform_AE(Gd, {n: float(sig_row[C.COL[n]]) for n in C.ARGS14},
                    add_args(float(sig_row[C.COL["chi2"]]), C.SIGNAL_FLAGS, None))
    h = waveform_AE(Gd, {n: float(fit_row[C.COL[n]]) for n in C.ARGS14},
                    add_args(float(fit_row[C.COL["chi2"]]), C.TEMPLATE_FLAGS, None))
    ss, hh, sh = inner(s, s), inner(h, h), inner(s, h)
    r = [a - b for a, b in zip(s, h)]
    return dict(overlap=float(sh / np.sqrt(ss * hh)), chi2=float(inner(r, r)), lnL=float(sh - 0.5 * hh),
                rho_s=float(np.sqrt(ss)), rho_h=float(np.sqrt(hh)))


def main():
    fits = np.load(C.SK_1PA_FIT)
    stored = np.load(C.SK_1PA_OVERLAP)
    out, grids = {}, {}
    for p in C.POINTS:
        sig = C.signal_row(p)
        dt = float(sig[C.COL["dt"]])
        if dt not in grids:
            grids[dt] = grid_light(C.T_FULL, dt)
        ev = score(grids[dt], sig, fits[int(p)])
        out[p] = dict(theta_inj=theta_of(sig), theta_final=theta_of(fits[int(p)]), final_eval=ev,
                      stored_overlap=float(stored[int(p)]))
        print(f"idx{p}: O={ev['overlap']:.12f} (stored {stored[int(p)]:.12f})  chi2={ev['chi2']:.4e}  "
              f"rho_s={ev['rho_s']:.4f}", flush=True)
    write_json(C.OLD_BEST_FITS, {"1pa": out})
    print(f"wrote {C.OLD_BEST_FITS}", flush=True)


if __name__ == "__main__":
    main()
