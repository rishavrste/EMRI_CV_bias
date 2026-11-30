"""Deviation forms for the 0PA template, and two quick CPU tests of them.

What a deviation is
-------------------
The trajectory ODE integrates four rates, X = pdot, edot, Omega_phi, Omega_r. A deviation adds to each of them

    X  +=  eta * S_X(p, e) * sum_k x_k g_kX(v),        v = p^(-1/2),   eta = m1 m2 / (m1 + m2)^2

    S_X    the shape the correction is measured in:
           "lead" = the leading PN shape of the rate (lead_shapes below)
           "0pa"  = the template's own 0PA rate (so the correction is relative)
    g_kX   simple functions of v (1, v, v^3, v^4, ...). Each one acts on some of the four rates.
    x_k    the free coefficients of the form.

A "form" is the list of g_k (with its S). Example, REL4_1 (the rel_4 form):

    X += eta * X_0PA * c_X * v       one coefficient per rate: c_p, c_e, c_Omphi, c_Omr

Expected coefficients
---------------------
Every form is linear in x. So the x that best reproduce the SuperKludge 1PA correction along a track come from one
weighted least-squares solve (fit below). These "expected" coefficients seed the phase fits of phase_fit_v3.py.

Tests
-----
    python forms_v3.py --rates
        expected coefficients and the part of the 1PA rate they leave unexplained, every grid track
        -> results/rates.json
    python forms_v3.py --dephase --grid EMRI --point 4
        one trajectory per form at the injection, with the expected coefficients, against the 1PA phases
        -> results/dephase_{grid}_idx{p}.json

The learned (SVD) bases that used to live here are in ../EMRI_SVD_RUN.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECK = HERE.parent / "check_models"
sys.path.insert(0, str(CHECK))
from sk_orders import CHANNELS                        # noqa: E402  (the SuperKludge 1PA functions)

RES = HERE / "results"
SUPERKLUDGE = Path("/home/svu/e1583490/packages_to_install/SuperKludge_r")
# The fits switch flux.py's own deviation off and add the form's instead (phase_fit_v3.slot_flux). So any branch with
# the PN_v_3 0PA and 1PA rates gives the same answer. LEAD7_CO differs from PN_v_3 only in its deviation: stored fits
# recomputed on it agree to 10 digits (2026-11-16).
BRANCHES = ("PN_v_3", "LEAD7_CO", "rel_4")
CH = tuple(CHANNELS)                                   # pdot, edot, Omega_phi, Omega_r
SLOTS = (0, 1, 3, 5)                                   # where those four sit in the ODE right-hand side
N_T = 400                                              # comparison times along a trajectory


def branch_check():
    """Stop unless SuperKludge_r is on one of BRANCHES."""
    branch = subprocess.run(["git", "-C", str(SUPERKLUDGE), "branch", "--show-current"],
                            capture_output=True, text=True).stdout.strip()
    print(f"SuperKludge_r branch: {branch}", flush=True)
    if branch not in BRANCHES:
        raise SystemExit(f"SuperKludge_r is on {branch!r}, need one of {BRANCHES}")


# ------------------------------------------------------------------------------------------------------------
# The rates: leading PN shapes, the 1PA functions, the template's 0PA rates. All shape (4, n).
# ------------------------------------------------------------------------------------------------------------
def lead_shapes(p, e):
    """Leading PN shape of each rate:
        pdot ~ (1-e^2)^1.5 (8 + 7e^2) / p^3.5
        edot ~ e (1-e^2)^1.5 (304 + 121e^2) / p^4.5
        Omega_phi, Omega_r ~ (1-e^2)^1.5 / p^2"""
    f = (1 - e * e) ** 1.5
    return np.array([f * (8 + 7 * e * e) / p ** 3.5,
                     e * f * (304 + 121 * e * e) / p ** 4.5,
                     f / p ** 2,
                     f / p ** 2])


def rates_1pa(a, p, e, chi2):
    """The SuperKludge 1PA functions X_1PA(a, p, e, chi2). The rate added at 1PA is eta times these."""
    return np.array([CHANNELS[ch][0](a, p, e, chi2) for ch in CH])


def rates_0pa(m1, m2, a, chi2, p, e):
    """The template's own 0PA rates at each (p, e), in the units the deviation is added in (the raw ODE rhs)."""
    from few.trajectory.ode.flux import SuperKludgeFlux
    flux = SuperKludgeFlux()
    flux.add_fixed_parameters(m1, m2, a, [chi2, 0, 0, 0, 0])          # 1PA off, deviation off
    rhs = np.array([flux(np.array([pi, ei, 1.0, 0.0, 0.0])).copy() for pi, ei in zip(p, e)])
    return rhs[:, SLOTS].T


# ------------------------------------------------------------------------------------------------------------
# The forms
#
# A basis function g takes v (and v0, the start of the track, for the "shifted" forms) and returns its value in
# each of the four rates, shape (4, len(v)). The helpers below say which rates a g acts on.
# ------------------------------------------------------------------------------------------------------------
def unit(k, g):
    """g in rate k only."""
    return lambda v, *v0: np.array([g(v, *v0) if c == k else 0 * v for c in range(4)])


def channels(ks, g):
    """g in the rates ks only."""
    return lambda v, *v0: np.array([g(v, *v0) if c in ks else 0 * v for c in range(4)])


def every(g):
    """g in all four rates, with one shared coefficient."""
    return lambda v, *v0: np.array([g(v, *v0)] * 4)


def per_rate(g):
    """Four basis functions, one coefficient per rate: [g in pdot, g in edot, g in Omega_phi, g in Omega_r]."""
    return [unit(k, g) for k in range(4)]


ONE = lambda v: 1 + 0 * v                             # noqa: E731
V1 = lambda v: v                                       # noqa: E731
V3 = lambda v: v ** 3                                  # noqa: E731
V4 = lambda v: v ** 4                                  # noqa: E731
FREQ = (2, 3)                                          # the two frequency rates, Omega_phi and Omega_r

# name: (shape S, basis list[, "v0"]). The coefficients are in the order of the basis list.
FORMS = {
    # leading shape, constant amplitudes: the old PN deviation, extended to the frequencies
    "B": ("lead", per_rate(ONE)),
    "V3": ("lead", per_rate(ONE) + [every(V3)]),
    # relative to the template's own 0PA rate
    "REL5_0": ("0pa", per_rate(ONE) + [every(V3)]),
    "REL5_1": ("0pa", per_rate(V1) + [every(V4)]),                    # c_X v + K v^4: EMRI_REL5_LM / IMRI_REL5_LM
    "REL4_1": ("0pa", per_rate(V1)),                                  # c_X v (REL5_1 without K): EMRI_rel_4
    "REL8_1": ("0pa", per_rate(V1) + per_rate(V4)),
    # v and v^3 on pdot and edot only, no frequency deviation (2026-11-29). Coefficients (c_p1, c_p3, c_e1, c_e3):
    #   pdot += eta pdot_0PA (c_p1 v + c_p3 v^3),   edot += eta edot_0PA (c_e1 v + c_e3 v^3)
    "REL4_PE13": ("0pa", [unit(0, V1), unit(0, V3), unit(1, V1), unit(1, V3)]),
    # REL5_1 with the v terms shifted to vanish at the start of the track (v0 = p0^-1/2 of the template)
    "REL5_1S": ("0pa", [unit(k, lambda v, v0: v - v0) for k in range(4)] + [every(lambda v, v0: v ** 4)], "v0"),
    "REL5_1S2": ("0pa", [unit(k, lambda v, v0: v - v0) for k in range(4)] + [every(lambda v, v0: v ** 4 - v0 ** 4)],
                 "v0"),
    # REL5_1 variants with extra frequency terms
    "REL5_3": ("0pa", [unit(0, V1), unit(1, V1), channels(FREQ, V1), channels(FREQ, V3), every(V4)]),
    "REL6": ("0pa", per_rate(V1) + [every(V4), channels(FREQ, V3)]),
    "REL5_2v": ("0pa", [unit(0, V1), unit(1, V1), channels(FREQ, V1), unit(2, V3), every(V4)]),
    "REL5_4_new": ("0pa", [unit(0, V1), unit(1, V1), channels(FREQ, V1), channels((0, 1), V4), channels(FREQ, V4)]),
    # leading shape with a v^3 (1.5PN) coefficient per rate: the a = +0.9 study
    "LEAD5_3": ("lead", [every(ONE)] + per_rate(V3)),
    "LEAD6_3": ("lead", [channels((0, 1), ONE), channels(FREQ, ONE)] + per_rate(V3)),
    "LEAD8_3": ("lead", per_rate(ONE) + per_rate(V3)),
    # LEAD8_3 with the two frequencies sharing a coefficient. LEAD7_CO is the form of EMRI_LEAD7_LM / IMRI_LEAD7_LM:
    # (C_p, C_e, C_Om, D_p, D_e, D_Omphi, D_Omr)
    "LEAD7_CO": ("lead", [unit(0, ONE), unit(1, ONE), channels(FREQ, ONE)] + per_rate(V3)),
    "LEAD7_DO": ("lead", per_rate(ONE) + [unit(0, V3), unit(1, V3), channels(FREQ, V3)]),
    "LEAD6_CDO": ("lead", [unit(0, ONE), unit(1, ONE), channels(FREQ, ONE), unit(0, V3), unit(1, V3), channels(FREQ, V3)]),
}


def make_forms():
    return dict(FORMS)


def shifted(form):
    """True for the forms whose basis also takes v0, the start of the track."""
    return len(form) > 2 and form[2] == "v0"


def design(form, v, v0=None):
    """Every basis function of the form at v: shape (n_coefficients, 4, len(v))."""
    if shifted(form) and v0 is None:
        raise ValueError("shifted form needs v0")
    extra = (v0,) if shifted(form) else ()
    return np.array([g(v, *extra) for g in form[1]])


def fit(form, S, v, target):
    """The expected coefficients: least squares of  S * sum_k x_k g_k  against the 1PA functions `target`.

    eta multiplies both the 1PA term and the deviation, so it cancels. Each rate is weighted by 1 / its rms, so the
    four rates count equally. v runs along the track, so v0 = v[0] for the shifted forms.
    Returns x and, per rate, the relative rms of the part of target that is left unexplained."""
    w = 1 / np.sqrt(np.mean(target ** 2, axis=1, keepdims=True))     # (4, 1): one weight per rate
    basis = design(form, v, v[0])                                     # (n_coeff, 4, n)
    A = (basis * S[None] * w[None]).reshape(len(basis), -1).T         # one row per (rate, sample)
    x = np.linalg.lstsq(A, (target * w).ravel(), rcond=None)[0]
    remainder = target - S * np.einsum("k,kcn->cn", x, basis)
    rel = np.sqrt(np.mean(remainder ** 2, axis=1) / np.mean(target ** 2, axis=1))
    return x, rel


# ------------------------------------------------------------------------------------------------------------
# Tracks and injections from disk
# ------------------------------------------------------------------------------------------------------------
def load_track(grid, point):
    """The injected 1PA track of a grid point (written by check_models/pn_orders.py)."""
    d = np.load(CHECK / "results" / f"track_{grid}_idx{point}.npz")
    return {k: (d[k] if d[k].ndim else float(d[k])) for k in d.files}


def track_inputs(tr, need_0pa):
    """What fit needs along a track: v, the shapes S ("lead", and "0pa" if asked) and the 1PA functions."""
    p, e = tr["p"], tr["e"]
    S = {"lead": lead_shapes(p, e)}
    if need_0pa:
        S["0pa"] = rates_0pa(tr["m1"], tr["m2"], tr["a"], tr["chi2"], p, e)
    return p ** -0.5, S, rates_1pa(tr["a"], p, e, tr["chi2"])


def injection(grid, point):
    """The injected parameters of a grid point, from the signal table."""
    from families import ovl
    row = ovl.signal_array(grid)[int(point)]
    return {n: float(row[ovl.COL[n]]) for n in ("m1", "m2", "a", "p0", "e0", "Phi_phi0", "Phi_r0", "chi2", "T")}


# ------------------------------------------------------------------------------------------------------------
# Trajectories with a form's deviation (used by the --dephase test)
# ------------------------------------------------------------------------------------------------------------
def make_dev_flux(form, x, v0=None):
    """A SuperKludgeFlux class that adds the deviation of `form` with fixed coefficients x.
    flux.py's own deviation is left off (deviation_included = 0 in the args). v0 = p0^-1/2, for the shifted forms."""
    from few.trajectory.ode.flux import SuperKludgeFlux
    kind, x = form[0], np.asarray(x)

    class DevFlux(SuperKludgeFlux):
        def modify_rhs(self, ydot, y, **kwargs):
            super().modify_rhs(ydot, y, **kwargs)
            p, e = float(y[0]), float(y[1])
            # ydot still holds the 0PA rates here (the template has 1PA off)
            S = lead_shapes(p, e) if kind == "lead" else ydot[list(SLOTS)].copy()
            g = design(form, np.array([p ** -0.5]), v0)[..., 0]       # (n_coeff, 4) at this v
            ydot[list(SLOTS)] += self.massratio * S * np.einsum("k,kc->c", x, g)

    DevFlux.__name__ = "SuperKludgeFlux"        # EMRIInspiral keys its SuperKludge set-up on this name
    return DevFlux


def phases(inj, flux_cls, args, t_eval):
    """Phi_phi and Phi_r at the times t_eval that come before the plunge."""
    from few.trajectory.inspiral import EMRIInspiral
    traj = EMRIInspiral(func=flux_cls)
    m = (inj["m1"], inj["m2"], inj["a"], inj["p0"], inj["e0"], 1.0)
    kw = dict(Phi_phi0=inj["Phi_phi0"], Phi_r0=inj["Phi_r0"], T=inj["T"], dt=10.0)
    t_end = traj(*m, *args, **kw)[0][-1]                              # first run: where it plunges
    out = traj(*m, *args, **kw, upsample=True, new_t=t_eval[t_eval <= t_end])
    return out[4], out[6]


def compare(sig, ph):
    """Phase difference, signal minus form: at the last common time and rms over the common times."""
    n = min(ph[0].size, sig[0].size)
    return dict(end_phi=float(sig[0][n - 1] - ph[0][n - 1]), end_r=float(sig[1][n - 1] - ph[1][n - 1]),
                rms_phi=float(np.sqrt(np.mean((sig[0][:n] - ph[0][:n]) ** 2))),
                rms_r=float(np.sqrt(np.mean((sig[1][:n] - ph[1][:n]) ** 2))))


# ------------------------------------------------------------------------------------------------------------
# The two tests
# ------------------------------------------------------------------------------------------------------------
def run_rates(forms):
    """--rates: fit every form on every grid track; print the worst rate's unexplained share."""
    names = list(forms)
    print("max over the four rates of the relative rms remainder\npoint        " + " ".join(f"{n:>11s}" for n in names))
    table = {}
    for grid in ("EMRI", "IMRI"):
        for i in range(25):
            tr = load_track(grid, i)
            v, S, target = track_inputs(tr, need_0pa=True)
            row = {n: fit(forms[n], S[forms[n][0]], v, target) for n in names}
            table[f"{grid}_{i}"] = dict(a=tr["a"], **{n: dict(x=list(map(float, x)), rel=list(map(float, rel)))
                                                     for n, (x, rel) in row.items()})
            print(f"{grid[0]} {i:2d} a={tr['a']:+.1f} " + " ".join(f"{max(row[n][1]):11.4f}" for n in names), flush=True)
    (RES / "rates.json").write_text(json.dumps(dict(points=table), indent=1))


def run_dephase(forms, grid, point):
    """--dephase: at the injection, each form with its expected coefficients against the 1PA phases."""
    from few.trajectory.ode.flux import SuperKludgeFlux
    inj, tr = injection(grid, point), load_track(grid, point)
    v, S, target = track_inputs(tr, need_0pa=True)
    t_eval = np.linspace(0, tr["t"][-1], N_T)

    def flags(evolve_1pa):                    # [chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included]
        return [inj["chi2"], evolve_1pa, 0, 0, 0]

    sig = phases(inj, SuperKludgeFlux, flags(1), t_eval)
    zero_pa = compare(sig, phases(inj, SuperKludgeFlux, flags(0), t_eval))
    res = {"0PA": dict(n_params=0, x=[], rate_rel=[1.0] * 4, **zero_pa)}
    for name, form in forms.items():
        x, rel = fit(form, S[form[0]], v, target)
        ph = phases(inj, make_dev_flux(form, x, inj["p0"] ** -0.5), flags(0), t_eval)
        res[name] = dict(n_params=len(form[1]), x=list(map(float, x)), rate_rel=list(map(float, rel)), **compare(sig, ph))
    for name, d in res.items():
        print(f"{grid} idx{point} {name:12s} ({d['n_params']}) rate rem max {max(d['rate_rel']):.4f}  end dPhi_phi "
              f"{d['end_phi']:+10.4f}  end dPhi_r {d['end_r']:+10.4f}  rms ({d['rms_phi']:.4f}, {d['rms_r']:.4f})",
              flush=True)
    (RES / f"dephase_{grid}_idx{point}.json").write_text(json.dumps(dict(injection=inj, forms=res), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rates", action="store_true")
    ap.add_argument("--dephase", action="store_true")
    ap.add_argument("--grid", choices=("EMRI", "IMRI"))
    ap.add_argument("--point")
    args = ap.parse_args()
    branch_check()
    RES.mkdir(exist_ok=True)
    if args.rates:
        run_rates(make_forms())
    if args.dephase:
        run_dephase(make_forms(), args.grid, args.point)


if __name__ == "__main__":
    main()
