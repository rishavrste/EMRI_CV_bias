"""Signal, template, inner product and SEF derivatives for one grid point (GPU).

config is the grid's config.py (EMRI_REL5_LM, IMRI_REL5_LM, EMRI_rel_4, ...), on sys.path through the entry script.
The deviation form is whatever SuperKludge_r's flux.py implements on the current branch (REL5_1, or REL4_1 on rel_4);
its coefficients are config.DEV_SLOTS.

Two levels, built once each:
    build_grid(xp, use_gpu, T, dt)   for one observation time T: the LISA response, the inner product <a|b>
                                     (A, E channels, noise weighted) and the StableEMRIFisher object (SEF)
    build_point(Gd, sig_row, names)  for one point at that T: the 1PA signal s (computed once), and the functions
                                     the LM calls (make_h, residual, chi2r, derivs)
    evaluate(P, vec)                 overlap, chi2 = <s-h|s-h>, lnL, rho_s, rho_h at one parameter vector
"""
import numpy as np

import config as C
from config import ARGS14, COL, DER_ORDER, DEV_SLOTS, GEN, NDELTA, ovl


# --- grid ------------------------------------------------------------------
# ------------------------------------------------------------------------------------------------------------
# One observation time
# ------------------------------------------------------------------------------------------------------------
def point_T_dt(sig_row):
    """Stored observation time [yr] and cadence [s] of a point."""
    return float(sig_row[COL["T"]]), float(sig_row[COL["dt"]])


def build_sef(T, dt, use_gpu):
    """The StableEMRIFisher object: SuperKludge waveform -> 2nd-generation TDI A, E -> noise-weighted derivatives.
    The response settings match ovl.build_response, so SEF's derivatives belong to the same waveform as make_h."""
    from few.waveform import GenerateEMRIWaveform
    from few.waveform.waveform import SuperKludgeWaveform
    from fastlisaresponse import ResponseWrapper
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.sensitivity import get_sensitivity, A2TDISens, E2TDISens
    from stableemrifisher.fisher import StableEMRIFisher

    gen_kwargs = {k: GEN[k] for k in ("inspiral_kwargs", "sum_kwargs", "mode_selector_kwargs")
                  if GEN[k] is not None}
    resp_kwargs = dict(Tobs=T, dt=dt, index_lambda=8, index_beta=7, t0=10000.0,
                       flip_hx=True, is_ecliptic_latitude=False, remove_garbage="zero",
                       orbits=EqualArmlengthOrbits(use_gpu=use_gpu),
                       force_backend="cuda12x" if use_gpu else "cpu", order=20,
                       tdi="2nd generation", tdi_chan="AE")   # A, E only, as in waveform_AE
    channels = [A2TDISens, E2TDISens]
    return StableEMRIFisher(
        waveform_class=SuperKludgeWaveform, waveform_class_kwargs=gen_kwargs,
        waveform_generator=GenerateEMRIWaveform,
        waveform_generator_kwargs=dict(return_list=False),
        ResponseWrapper=ResponseWrapper, ResponseWrapper_kwargs=resp_kwargs,
        noise_model=get_sensitivity, noise_kwargs=[{"sens_fn": c} for c in channels],
        channels=channels, T=T, dt=dt, stats_for_nerds=False, deriv_type="stable",
        use_gpu=use_gpu, stability_plot=False, der_order=DER_ORDER, Ndelta=NDELTA,
        return_derivatives=False)


def build_grid(xp, use_gpu, T, dt):
    """Response, inner product and SEF for observation time T [yr] and cadence dt [s]; a T below a
    point's stored one observes the same source for less time."""
    Gd = dict(T=T, dt=dt, xp=xp, resp=ovl.build_response(T, dt, use_gpu, GEN),
              inner=ovl.make_inner(xp, dt, C.DROP_DC), sef=build_sef(T, dt, use_gpu))
    print(f"[{C.GRID}] T={T} yr dt={dt} s drop_dc={C.DROP_DC} use_gpu={use_gpu} gen={GEN}", flush=True)
    return Gd


# --- one point -------------------------------------------------------------
# ------------------------------------------------------------------------------------------------------------
# One point
# ------------------------------------------------------------------------------------------------------------
def add_args(chi2, flags, dev):
    """The trailing waveform arguments, in flux.py's additional_args order:
        [chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included, *C.DEV_SLOTS]
    flags = (evolve_1PA, evolve_primary, evolve_2PA). dev = {name: value} switches the deviation on, None off."""
    on = dev is not None
    return [chi2, *flags, on] + [float(dev[n]) if on else 0.0 for n in DEV_SLOTS]


def waveform_AE(Gd, p14, args):
    """The [A, E] TDI channels for the 14 waveform parameters p14 and the trailing args."""
    resp, xp = Gd["resp"], Gd["xp"]
    out = resp(*[p14[n] for n in ARGS14], *args, T=Gd["T"], dt=Gd["dt"])
    return [xp.asarray(c) for c in out[:2]]


def step_grids(names, vec):
    """Absolute SEF step grids, {name: trial steps}. SEF's own search is relative to the parameter value, which
    fails near zero (an a = 0 point gets ~3e-9 spin steps). So C.ZERO_STEPS is used where |value| < C.NEAR_ZERO[name],
    and C.ALWAYS_ABSOLUTE for the parameters listed there."""
    near = {n: C.ZERO_STEPS for n, v in zip(names, vec)
            if n in C.NEAR_ZERO and abs(float(v)) < C.NEAR_ZERO[n]}
    return {**near, **{n: C.ALWAYS_ABSOLUTE[n] for n in names if n in C.ALWAYS_ABSOLUTE}}


def build_point(Gd, sig_row, names, fixed=None):
    """The model functions at one grid point, as a dict P:

        names     the fitted parameters (the order of every vector below)
        s         the 1PA signal [A, E], from the injected sig_row
        make_h    vec -> the 0PA + deviation template [A, E]
        residual  h -> s - h
        chi2r     vec -> <s - h|s - h>  (1e30 if the waveform fails)
        derivs    (vec, deltas) -> SEF derivatives d_i h and the steps used
        inner     the inner product

    Waveform parameters not in names stay at the injection. A deviation coefficient not in names stays at its value
    in fixed, else at C.DEV_INJ. chi2 (secondary spin): the signal always has the injected value; the template takes
    it from vec when "chi2" is in names (a fitted parameter, IMRI_1PA_rel_4), else the injected value too.
    """
    base = {n: float(sig_row[COL[n]]) for n in ARGS14}      # the 14 injected waveform parameters
    held = dict(fixed or {})
    chi2 = float(sig_row[COL["chi2"]])                      # injected secondary spin
    # signal: C.SIGNAL_FLAGS (1PA, or 1PA + 2PA), deviation off; computed once per point and T
    s = waveform_AE(Gd, base, add_args(chi2, C.SIGNAL_FLAGS, None))
    inner, sef, xp = Gd["inner"], Gd["sef"], Gd["xp"]

    def split(vec):
        """vec -> (the 14 waveform parameters, the deviation coefficients {name: value}, the template's chi2)."""
        v = dict(zip(names, map(float, vec)))
        p = dict(base)
        p.update({n: x for n, x in v.items() if n in ARGS14})
        return p, {n: v.get(n, held.get(n, C.DEV_INJ[n])) for n in DEV_SLOTS}, v.get("chi2", chi2)

    def make_h(vec):
        """Template [A, E] at vec: C.TEMPLATE_FLAGS, deviation on with vec's coefficients."""
        p, dev, chi = split(vec)
        return waveform_AE(Gd, p, add_args(chi, C.TEMPLATE_FLAGS, dev))

    def residual(h):
        return [a - b for a, b in zip(s, h)]                # s - h per TDI channel

    def chi2r(vec):
        """<s - h|s - h> at vec; 1e30 if the waveform fails (the LM then rejects the step)."""
        try:
            r = residual(make_h(vec))
            return inner(r, r)
        except Exception:                                   # noqa: BLE001  failed waveform
            return 1e30

    def derivs(vec, deltas, delta_range=None):
        """d_i h at vec from SEF, as a list of [A, E] arrays (one per name), and the steps SEF used.

        deltas = None: SEF searches for stable steps (Ndelta trial steps per parameter, from step_grids, or from
        delta_range where it names a parameter). deltas = a previous result: those steps are reused, no search.
        The deviation coefficients (and chi2) are add_param_args entries, which SEF differentiates by name."""
        if deltas is None:
            delta_range = {**step_grids(names, vec), **(delta_range or {})} or None
        p, dev, chi = split(vec)
        wp = {("xI0" if n == "x0" else n): x for n, x in p.items()}       # SEF's name for x0
        f1, fp, f2 = C.TEMPLATE_FLAGS
        apa = {"chi2": chi, "1PA": f1, "evolve_primary": fp, "2PA": f2,
               "deviation_included": True, **dev}               # dict order = additional_args order
        dH, _ = sef(wave_params=wp, param_names=names, add_param_args=apa, deltas=deltas,
                    live_dangerously=False, stability_plot=False, der_order=DER_ORDER,
                    Ndelta=(NDELTA if deltas is None else None), delta_range=delta_range,
                    return_derivatives=True,
                    plunge_check=False, filename=None)
        return [[xp.asarray(dH[j][0]), xp.asarray(dH[j][1])] for j in range(len(names))], sef.deltas

    return dict(names=list(names), s=s, make_h=make_h, residual=residual, chi2r=chi2r,
                derivs=derivs, inner=inner)


def evaluate(P, vec):
    """At vec: overlap <s|h>/sqrt(<s|s><h|h>), chi2 = <s-h|s-h>, lnL = <s|h> - <h|h>/2, and the SNRs of s and h."""
    inner, s = P["inner"], P["s"]
    h = P["make_h"](vec)
    ss, hh, sh = inner(s, s), inner(h, h), inner(s, h)
    r = P["residual"](h)
    return dict(overlap=float(sh / np.sqrt(ss * hh)), chi2=float(inner(r, r)),
                lnL=float(sh - 0.5 * hh), rho_s=float(np.sqrt(ss)), rho_h=float(np.sqrt(hh)))
