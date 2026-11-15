"""EMRI diverse grid points (set 2): 0PA + PN and 0PA + simple, SEEDED FROM THE 0PA BEST FIT.

Six grid points (a, e0): idx3 (0.5, 0.1), idx5 (-0.9, 0.2), idx11 (-0.5, 0.3),
                         idx17 (0.0, 0.4), idx20 (-0.9, 0.5), idx24 (0.9, 0.5).

For each point we run BOTH deviation models, each started from that point's 0PA best fit
(9 params, from gauss_cv_emri_grid_diverse2.py's from_MAP 0PA run) with dev_1 = dev_2 = 0.
Starting exactly at the 0PA optimum, the CV climb can only move uphill, so every result is
guaranteed >= the 0PA overlap (removes the from_MAP seeding artifact and unlocks PN gains
the MAP seed misses at well-fit points).

    6 points x 2 models (PN, simple) = 12 CV climbs.

Hybrid-branch SuperKludgeFlux wiring:
    PN     : C_p (idx 5) = dev_1, C_e (idx 6) = dev_2   (additive 2.5PN pdot/edot)
    simple : del_0_p (idx 7) = dev_1, del_0_e (idx 8) = dev_2   (multiplicative Edot/Ldot)

All runs: dt=10, T=2.5, nchannels=3, no noise, chi2 (secondary spin) = 0.95.
Requires SuperKludge_r on the 'hybrid' branch.

Run:  python gauss_cv_emri_grid_diverse2_dev_from_0pa.py
"""

import json
import os
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src_runs", "EMRI")   # results of these runs (src holds code only)
from datetime import datetime, timezone

import numpy as np
from scipy.optimize import minimize

from few.waveform import GenerateEMRIWaveform
from few.waveform.waveform import SuperKludgeWaveform
from fastlisaresponse import ResponseWrapper
from lisatools.detector import EqualArmlengthOrbits
from lisatools.sensitivity import get_sensitivity, A1TDISens, E1TDISens, T1TDISens
from stableemrifisher.utils import generate_PSD, inner_product, fishinv
from stableemrifisher.fisher import StableEMRIFisher

try:
    import cupy as cp
    xp = cp
except ImportError:
    xp = np
    print("[INFO] CuPy not found, using NumPy instead.")


# --- deviation wiring (hybrid branch), per model ---------------------------
def pn_tail(d1, d2):     return [d1, d2, 0.0, 0.0]                                  # C_p(5), C_e(6)
def pn_apa(d1, d2):      return {"dev_1": d1, "dev_2": d2, "del_0_p": 0.0, "del_0_e": 0.0}
def simple_tail(d1, d2): return [0.0, 0.0, d1, d2]                                  # del_0_p(7), del_0_e(8)
def simple_apa(d1, d2):  return {"C_p": 0.0, "C_e": 0.0, "dev_1": d1, "dev_2": d2}

PARAMS_11 = ["m1", "m2", "a", "p0", "e0", "qS", "phiS", "Phi_phi0", "Phi_r0", "dev_1", "dev_2"]

MODELS = {
    "PN":     dict(tail=pn_tail,     apa=pn_apa),
    "simple": dict(tail=simple_tail, apa=simple_apa),
}


# --- controls --------------------------------------------------------------
F_MIN = 1e-5
NDELTA = 12
RECOMPUTE_DELTAS_EVERY = 5
OVERLAP_TARGET = 0.9999999999
LAMBDA0, LM_MAX_ITERS, MAX_INNER, REL_TOL = 1e-2, 150, 30, 1e-9
NM_MAXITER, NM_STEP = 1000, 2.0

use_gpu = True
nchannels = 3
param_names_14 = ["m1", "m2", "a", "p0", "e0", "xI0", "dist", "qS", "phiS",
                  "qK", "phiK", "Phi_phi0", "Phi_theta0", "Phi_r0"]
DT, T, CHI2 = 10.0, 2.5, 0.95


def _sig(a, p0, e0, dist):
    return {"m1": 1e6, "m2": 10.0, "a": a, "p0": p0, "e0": e0, "xI0": 1.0, "dist": dist,
            "qS": 1.0471975511965976, "phiS": 0.7853981633974483, "qK": 0.6283185307179586,
            "phiK": 0.5235987755982988, "Phi_phi0": 0.1, "Phi_theta0": 0.2, "Phi_r0": 0.3,
            "dev_1": 0.0, "dev_2": 0.0}


SIG = {
    "idx3":  _sig(0.5,  9.987641937579998,  0.1, 9.414980595910297),
    "idx5":  _sig(-0.9, 13.122559320333108, 0.2, 3.0324274273280873),
    "idx11": _sig(-0.5, 12.255354927771608, 0.3, 4.4616428166698565),
    "idx17": _sig(0.0,  11.104224019622757, 0.4, 6.926568915250337),
    "idx20": _sig(-0.9, 13.302718414742197, 0.5, 4.121669070558761),
    "idx24": _sig(0.9,  8.926976081703573,  0.5, 14.334976856664628),
}

# start_0pa = the 0PA best fit (9 params) from the diverse2 from_MAP 0PA run.
POINTS = [
    dict(name="idx3", a=0.5, e0=0.1, ov_0pa=0.9998803215017041, signal_param=SIG["idx3"],
         start_0pa=[1000016.5703865323, 10.000071025888891, 0.5000316866018595, 9.987503844327515,
                    0.09998769397715761, 1.0462910749294652, 0.784279599893177,
                    0.09693573660083404, 0.20728489161257063]),
    dict(name="idx5", a=-0.9, e0=0.2, ov_0pa=0.9999852981874162, signal_param=SIG["idx5"],
         start_0pa=[1000059.6505883028, 10.000080853079092, -0.8998281858261038, 13.121963034921146,
                    0.19998768770725073, 1.0460621365796432, 0.7854369417783729,
                    0.10476002189080197, 0.2892320560284472]),
    dict(name="idx11", a=-0.5, e0=0.3, ov_0pa=0.99998289406324, signal_param=SIG["idx11"],
         start_0pa=[1000060.5368472723, 10.000114359422101, -0.49985470388196057, 12.254810227922711,
                    0.29999053048712404, 1.0462114850678637, 0.7853148752520462,
                    0.10485747877629341, 0.29067577218548135]),
    dict(name="idx17", a=0.0, e0=0.4, ov_0pa=0.9999627910169843, signal_param=SIG["idx17"],
         start_0pa=[1000060.6927734533, 10.000173785230864, 0.00010997550556886966, 11.103759246986689,
                    0.39999158931409734, 1.0461912156843725, 0.7850739671909345,
                    0.10515920523946738, 0.2894057671434577]),
    dict(name="idx20", a=-0.9, e0=0.5, ov_0pa=0.9999946735954659, signal_param=SIG["idx20"],
         start_0pa=[999892.3343376793, 9.999638039171202, -0.9001763442473382, 13.303408920721337,
                    0.5000133497489407, 1.0473074477641067, 0.7854761431857625,
                    0.10411437672087236, 0.30096275630888714]),
    dict(name="idx24", a=0.9, e0=0.5, ov_0pa=0.9954962715024418, signal_param=SIG["idx24"],
         start_0pa=[1000011.1845337861, 10.000191590897293, 0.9000128462239749, 8.926937860476121,
                    0.4999958475170689, 1.045804085870438, 0.7818325211083005,
                    0.28505609091200323, 0.184787851472214]),
]


# --- helpers ---------------------------------------------------------------
def _to_float(x):
    return float(x.get()) if hasattr(x, "get") else float(x)


def make_freq_mask(n, dt, fmin):
    return (xp.fft.rfftfreq(n, dt) > fmin)[1:]


def highpass_clip(w, dt, fmin):
    n = w.shape[-1]
    f = xp.fft.rfftfreq(n, dt)
    return xp.fft.irfft(xp.fft.rfft(w, axis=-1) * (f >= fmin), n=n, axis=-1)


def build_context(case, mcfg):
    sp = case["signal_param"]
    dev_tail, dev_apa = mcfg["tail"], mcfg["apa"]
    channels = [A1TDISens, E1TDISens, T1TDISens][:nchannels]
    tdi_chan = {2: "AE", 3: "AET"}[nchannels]
    noise_kwargs = [{"sens_fn": ch} for ch in channels]

    def rkw():
        return dict(Tobs=T, t0=10000.0, dt=DT, index_lambda=8, index_beta=7, flip_hx=True,
                    is_ecliptic_latitude=False, remove_garbage="zero",
                    orbits=EqualArmlengthOrbits(use_gpu=use_gpu),
                    force_backend="cuda12x" if use_gpu else "cpu",
                    order=20, tdi="1st generation", tdi_chan=tdi_chan)

    wfm = GenerateEMRIWaveform(SuperKludgeWaveform,
                               sum_kwargs=dict(pad_output=True, odd_len=True),
                               return_list=False, use_gpu=use_gpu)
    wresp = ResponseWrapper(waveform_gen=wfm, **rkw())

    def resp_args(vec, evolve_1pa, deviation_on):
        p = {n: sp[n] for n in param_names_14}
        p.update(dict(zip(PARAMS_11, vec)))
        tail = [CHI2, evolve_1pa, False, False, deviation_on]
        if deviation_on:
            tail = tail + dev_tail(vec[9], vec[10])
        return [p[n] for n in param_names_14] + tail

    def make0(vec):                                    # 0PA + deviation template
        return xp.array(wresp(*resp_args(vec, False, True)))[:nchannels, :]

    true_inf = np.array([sp[n] for n in PARAMS_11])
    s = highpass_clip(xp.array(wresp(*resp_args(true_inf, True, False)))[:nchannels, :], DT, F_MIN)
    PSD = xp.array(generate_PSD(waveform=s, dt=DT, noise_PSD=get_sensitivity,
                                channels=channels, noise_kwargs=noise_kwargs, use_gpu=use_gpu))
    fmask = make_freq_mask(s.shape[-1], DT, F_MIN)

    def ip(a, b):
        return _to_float(inner_product(a, b, PSD=PSD, dt=DT, freq_mask=fmask, use_gpu=use_gpu))

    def ov(vec):
        h = make0(vec)
        return ip(s, h) / np.sqrt(ip(s, s) * ip(h, h))

    def chi2r(vec):
        try:
            r = s - make0(vec)
            return ip(r, r)
        except Exception:
            return 1e30

    sef = StableEMRIFisher(
        waveform_class=SuperKludgeWaveform,
        waveform_class_kwargs=dict(sum_kwargs=dict(pad_output=True, odd_len=True)),
        waveform_generator=GenerateEMRIWaveform,
        waveform_generator_kwargs=dict(return_list=False),
        ResponseWrapper=ResponseWrapper, ResponseWrapper_kwargs=rkw(),
        stats_for_nerds=False, use_gpu=use_gpu, deriv_type="stable",
        noise_model=get_sensitivity, noise_kwargs=noise_kwargs, channels=channels,
        T=T, dt=DT, stability_plot=False, der_order=6, Ndelta=NDELTA,
        plunge_check=True, return_derivatives=True)

    def fisher_derivs(vec, dl):
        wp = {n: sp[n] for n in param_names_14}
        wp.update(dict(zip(PARAMS_11, vec)))
        apa = {"chi2": CHI2, "evolve_1PA": False, "evolve_primary": False,
               "evolve_2PA": False, "deviation_included": True}
        apa.update(dev_apa(vec[9], vec[10]))
        F = sef(wave_params={n: wp[n] for n in param_names_14}, param_names=PARAMS_11,
                add_param_args=apa, deltas=dl, live_dangerously=False, stability_plot=False,
                der_order=8, Ndelta=(NDELTA if dl is None else None))
        return np.asarray(F[-1], dtype=float), xp.array(F[0]), sef.deltas

    return dict(make0=make0, ov=ov, chi2r=chi2r, ip=ip, s=s,
                fisher_derivs=fisher_derivs, snr=float(np.sqrt(ip(s, s))))


# --- optimisers ------------------------------------------------------------
def lm_climb(ctx, theta0, tag=""):
    ov, chi2r, fisher_derivs, s, ip, make0 = (ctx["ov"], ctx["chi2r"], ctx["fisher_derivs"],
                                              ctx["s"], ctx["ip"], ctx["make0"])
    npar = len(theta0)
    cur = np.array(theta0, dtype=float)
    lam, nu, dl, sigma = LAMBDA0, 2.0, None, np.ones(npar)
    for it in range(LM_MAX_ITERS):
        if it % RECOMPUTE_DELTAS_EVERY == 0:
            dl = None
        G, dH, deltas = fisher_derivs(cur, dl)
        if dl is None:
            dl = deltas
        h = make0(cur)
        r = s - h
        g = np.array([ip(dH[j], r) for j in range(npar)])
        sigma = np.sqrt(np.abs(np.diag(fishinv(cur[0], G, index_of_M=0))))
        c0 = ip(r, r)
        ovc = ip(s, h) / np.sqrt(ip(s, s) * ip(h, h))
        if ovc > OVERLAP_TARGET:
            break
        dvec = np.abs(np.diag(G)) + 1e-30
        delta, ok, rel = np.zeros(npar), False, 0.0
        for _ in range(MAX_INNER):
            try:
                delta = np.linalg.solve(G + lam * np.diag(dvec), g)
            except np.linalg.LinAlgError:
                lam *= nu; nu *= 2.0; continue
            pred = float(delta @ (g + lam * dvec * delta))
            rho = (c0 - chi2r(cur + delta)) / pred if pred > 0 else -1.0
            if rho > 0.0:
                lam *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3); nu = 2.0
                rel = (c0 - chi2r(cur + delta)) / c0; ok = True; break
            lam *= nu; nu *= 2.0
        print(f"    CV{tag} it {it:>3} lam={lam:.1e} ov={ovc:.7f} chi2={c0:.3e} rel={rel:.1e}")
        if not ok:
            break
        cur = cur + delta
        if rel < REL_TOL:
            break
    return cur, ov(cur), sigma


def nm_refine(ctx, theta0, sigma, maxiter):
    chi2r, ov = ctx["chi2r"], ctx["ov"]
    n = len(theta0)
    simplex = np.vstack([np.zeros(n)] + [NM_STEP * np.eye(n)[i] for i in range(n)])
    res = minimize(lambda x: chi2r(theta0 + x * sigma), np.zeros(n), method="Nelder-Mead",
                   options=dict(initial_simplex=simplex, maxiter=maxiter,
                                xatol=1e-4, fatol=1e-4, adaptive=True))
    cand = theta0 + res.x * sigma
    ok = ov(cand) > ov(theta0)
    print(f"    NM  nfev={res.nfev} ov {ov(theta0):.7f} -> {ov(cand):.7f} (accepted={ok})")
    return cand if ok else theta0


def cv_from(ctx, tag, start):
    theta = np.array(start, dtype=float)
    print(f"    start overlap = {ctx['ov'](theta):.7f}")
    theta, ov1, sigma = lm_climb(ctx, theta, tag=f" {tag}#1")
    if ov1 < OVERLAP_TARGET:
        theta = nm_refine(ctx, theta, sigma, NM_MAXITER)
        theta, ov1, sigma = lm_climb(ctx, theta, tag=f" {tag}#2")
    return dict(ov_start=float(ctx["ov"](start)), ov_final=float(ctx["ov"](theta)),
                chi2=float(ctx["chi2r"](theta)), params=theta.copy(),
                start=np.array(start, dtype=float))


# --- driver ----------------------------------------------------------------
JSON_PATH = os.path.join(DATA_DIR,
                         "results_emri_grid_diverse2_dev_from_0pa.json")


def _jsonable(records):
    pts, order = {}, []
    for r in records:
        if r["point"] not in pts:
            pts[r["point"]] = {"name": r["point"], "a": r["a"], "e0": r["e0"],
                               "snr": r["snr"], "ov_0pa": r["ov_0pa"], "runs": {}}
            order.append(r["point"])
        pts[r["point"]]["runs"][r["model"]] = {
            "ov_start": r["ov_start"], "ov_final": r["ov_final"], "chi2": r["chi2"],
            "beats_0pa": bool(r["ov_final"] >= r["ov_0pa"] - 1e-9),
            "start_params": r["start_params"], "params": r["params"]}
    return {"system": "EMRI_grid_diverse2", "branch": "hybrid",
            "model": "0PA + deviation (seeded from 0PA best fit)", "models": list(MODELS),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "points": [pts[n] for n in order]}


def save_json(records):
    with open(JSON_PATH, "w") as f:
        json.dump(_jsonable(records), f, indent=2)


def main():
    records = []
    for case in POINTS:
        start = list(case["start_0pa"]) + [0.0, 0.0]
        for mname, mcfg in MODELS.items():
            ctx = build_context(case, mcfg)
            print("=" * 70)
            print(f"[{case['name']} | model={mname} | from 0PA best fit]  SNR={ctx['snr']:.2f}  "
                  f"(0PA ref = {case['ov_0pa']:.6f})")
            d = cv_from(ctx, f"{case['name']}/{mname}", start)
            records.append(dict(
                point=case["name"], a=case["a"], e0=case["e0"],
                model=mname, snr=ctx["snr"], ov_0pa=case["ov_0pa"],
                ov_start=d["ov_start"], ov_final=d["ov_final"], chi2=d["chi2"],
                start_params=[float(x) for x in d["start"]],
                params=[float(x) for x in d["params"]]))
            save_json(records)

    print("\n" + "=" * 70)
    print("EMRI diverse set 2: 0PA + PN / simple, seeded from 0PA best fit")
    print(f"{'point':6} {'a':>5} {'e0':>4} {'model':>7} {'ov@0PAfit':>11} {'ov@CV':>11} "
          f"{'chi2':>11} {'ov@0PA':>11} {'>=0PA?':>7}")
    for r in records:
        flag = "YES" if r["ov_final"] >= r["ov_0pa"] - 1e-9 else "no"
        print(f"{r['point']:6} {r['a']:>5.1f} {r['e0']:>4.1f} {r['model']:>7} {r['ov_start']:>11.6f} "
              f"{r['ov_final']:>11.6f} {r['chi2']:>11.3e} {r['ov_0pa']:>11.6f} {flag:>7}")

    print("\noptimized 11-param points  [m1, m2, a, p0, e0, qS, phiS, Phi_phi0, Phi_r0, dev_1, dev_2]:")
    for r in records:
        print(f"[{r['point']} {r['model']}] ov={r['ov_final']:.6f} = "
              f"[{', '.join(f'{v:.8e}' for v in r['params'])}]")

    save_json(records)
    print(f"\n[saved] all results -> {JSON_PATH}")


if __name__ == "__main__":
    main()
