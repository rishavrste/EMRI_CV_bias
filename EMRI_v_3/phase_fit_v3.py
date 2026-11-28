"""CPU phase fit of one deviation form at one grid point: a cheap proxy for the bias.

Signal and template
-------------------
    signal    the SuperKludge 1PA trajectory at the injection
    template  the 0PA trajectory plus the form's deviation (forms_v3.py)

Only the orbital phases are compared, Phi_phi and Phi_r, at N_T times evenly spaced up to 99% of the signal's span.
The residual is the 2 N_T numbers  [Phi_phi, Phi_r]_signal - [Phi_phi, Phi_r]_template,  and scipy's least_squares
minimises its sum of squares. There is no waveform, detector or noise weighting: the result ranks forms and gives
starting points, it is not a likelihood.

Two fits per point, one after the other
---------------------------------------
    at_injection  m1, m2, a, p0, e0 and the phases are held at the injection; only the coefficients move.
                  Start: the rate fit along the track (forms_v3.fit, the "expected" coefficients).
    free          the coefficients and m1, m2, a, p0, e0, Phi_phi0, Phi_r0 all move. Start: the at_injection fit.
                  How far the physical parameters move is the bias proxy.

-> results/phase_fit_{grid}_idx{p}_{form}.json, rewritten after each of the two fits.
Run:  python phase_fit_v3.py --grid EMRI --point 4 --form REL5_1 > logs/phase_fit_EMRI_idx4_REL5_1.log
"""
import argparse
import json
import time

import numpy as np
from scipy.optimize import least_squares

import forms_v3 as V

FORMS = ("0PA",) + tuple(V.FORMS)
PHYS_FREE = ["m1", "m2", "a", "p0", "e0", "Phi_phi0", "Phi_r0"]
N_T = 400                    # comparison times
T_FRACTION = 0.99            # stop comparing a little before the signal plunges
MAX_NFEV = 60                # residual evaluations allowed per fit, times (number of parameters + 1)
FAIL = 1e3                   # residual of a trial that plunges before the last comparison time (acts as a wall)
# finite-difference steps for the Jacobian, relative to the parameter value
STEP = dict(m1=1e-8, m2=1e-7, a=1e-6, p0=1e-7, e0=1e-6, Phi_phi0=1e-5, Phi_r0=1e-5)
COEFF_STEP = 1e-4
N_SLOTS = 5                  # flux.py reads coefficients from additional_args[5:10]; more go through SlotFlux.EXTRA


# ------------------------------------------------------------------------------------------------------------
# The template flux
# ------------------------------------------------------------------------------------------------------------
def slot_flux(form):
    """A SuperKludgeFlux class that adds `form`'s deviation instead of flux.py's own.

    The coefficients arrive the way the waveform passes them: in additional_args, which flux.py stores in dev_c.
    A form with more than N_SLOTS coefficients gets the rest through SlotFlux.EXTRA, set before each trajectory.
    rel5_lm/make_seeds.py relies on this to run the same fit through flux.py's own deviation.
    """
    from few.trajectory.ode.flux import SuperKludgeFlux
    kind, n = form[0], len(form[1])

    class SlotFlux(SuperKludgeFlux):
        V0 = None                                       # p0^-1/2 of the current trial, for the shifted forms
        EXTRA = np.zeros(max(n - N_SLOTS, 0))

        def deviation_terms(self, *args):              # switch flux.py's own deviation off
            return np.zeros(4)

        def modify_rhs(self, ydot, y, **kwargs):
            zero_pa = ydot[list(V.SLOTS)].copy()        # the 0PA rates, before anything is added (1PA is off)
            super().modify_rhs(ydot, y, **kwargs)
            if not self.deviation_included:
                return
            p, e = float(y[0]), float(y[1])
            S = V.lead_shapes(p, e) if kind == "lead" else zero_pa
            g = V.design(form, np.array([p ** -0.5]), SlotFlux.V0)[..., 0]           # (n_coeff, 4) at this v
            c = np.concatenate([np.asarray(self.dev_c[:min(n, N_SLOTS)], dtype=float), SlotFlux.EXTRA])
            ydot[list(V.SLOTS)] += self.massratio * S * (c @ g)

    SlotFlux.__name__ = "SuperKludgeFlux"     # EMRIInspiral keys its SuperKludge set-up on this name
    return SlotFlux


# ------------------------------------------------------------------------------------------------------------
# The residual
# ------------------------------------------------------------------------------------------------------------
class Problem:
    """Phase residual of one form against the 1PA signal of one grid point.

    The signal phases are computed once here, at the fixed times self.t. residual(theta, coeffs) then costs one
    template trajectory (two, counting the run that finds the plunge time)."""

    def __init__(self, grid, point, form_name, forms):
        from few.trajectory.inspiral import EMRIInspiral
        from few.trajectory.ode.flux import SuperKludgeFlux
        self.inj = V.injection(grid, point)
        self.form = forms.get(form_name)                # None for plain 0PA
        self.n_c = 0 if self.form is None else len(self.form[1])
        self.flux = SuperKludgeFlux if self.form is None else slot_flux(self.form)
        self.traj = EMRIInspiral(func=self.flux)

        # The signal: plain SuperKludge with 1PA on and no deviation
        sig_traj = EMRIInspiral(func=SuperKludgeFlux)
        args = [self.inj["chi2"], 1, 0, 0, 0] + [0.0] * N_SLOTS       # chi2, evolve_1PA = 1, ..., deviation off
        t_end = sig_traj(*self.masses(self.inj), *args, **self.kw(self.inj))[0][-1]
        self.t = np.linspace(0.0, T_FRACTION * t_end, N_T)
        out = sig_traj(*self.masses(self.inj), *args, **self.kw(self.inj), upsample=True, new_t=self.t)
        self.sig = np.concatenate([out[4], out[6]])     # [Phi_phi(t), Phi_r(t)]
        self.n_eval = 0

    @staticmethod
    def masses(theta):
        """The positional trajectory arguments m1, m2, a, p0, e0, x0 (x0 = 1: equatorial prograde)."""
        return theta["m1"], theta["m2"], theta["a"], theta["p0"], theta["e0"], 1.0

    def kw(self, theta):
        return dict(Phi_phi0=theta["Phi_phi0"], Phi_r0=theta["Phi_r0"], T=self.inj["T"], dt=10.0)

    def residual(self, theta, coeffs):
        """[Phi_phi, Phi_r] of the signal minus the template at self.t. FAIL everywhere if the trial plunges
        before the last comparison time or the trajectory fails."""
        self.n_eval += 1
        # flux args: chi2, 1PA off, ..., deviation on if the form has coefficients, then the first N_SLOTS of them
        c = list(coeffs[:N_SLOTS]) + [0.0] * (N_SLOTS - min(len(coeffs), N_SLOTS))
        args = [self.inj["chi2"], 0, 0, 0, int(self.n_c > 0), *c]
        self.flux.V0 = theta["p0"] ** -0.5
        if self.n_c > N_SLOTS:
            self.flux.EXTRA = np.asarray(coeffs[N_SLOTS:], dtype=float)
        try:
            t_end = self.traj(*self.masses(theta), *args, **self.kw(theta))[0][-1]
            if t_end < self.t[-1] * (1 - 1e-9):
                return np.full(self.sig.size, FAIL)
            out = self.traj(*self.masses(theta), *args, **self.kw(theta), upsample=True, new_t=self.t)
        except Exception:                               # noqa: BLE001  an invalid trial point
            return np.full(self.sig.size, FAIL)
        return self.sig - np.concatenate([out[4], out[6]])


def summary(r):
    """rms and final value of the Phi_phi and Phi_r halves of a residual."""
    phi, rr = np.split(r, 2)
    return dict(rms_phi=float(np.sqrt(np.mean(phi ** 2))), rms_r=float(np.sqrt(np.mean(rr ** 2))),
                end_phi=float(phi[-1]), end_r=float(rr[-1]))


# ------------------------------------------------------------------------------------------------------------
# The fits
# ------------------------------------------------------------------------------------------------------------
def fit(P, theta0, c0, free_phys):
    """Minimise |residual|^2 from (theta0, c0). The coefficients always move; with free_phys the PHYS_FREE
    parameters move too. Returns the record, the fitted theta and the fitted coefficients."""
    # least_squares works on one flat vector x = [free physical parameters..., coefficients...]
    pnames = PHYS_FREE if free_phys else []
    x0 = np.array([theta0[n] for n in pnames] + list(c0))
    steps = np.array([STEP[n] for n in pnames] + [COEFF_STEP] * len(c0))

    def split(x):
        """x -> (full theta dict, coefficients)."""
        return dict(theta0, **dict(zip(pnames, x[:len(pnames)]))), x[len(pnames):]

    def res(x):
        return P.residual(*split(x))

    start = summary(res(x0))
    if x0.size == 0:                                    # plain 0PA at the injection: nothing to fit
        return dict(start=start, final=start, nfev=1, coeffs=[], shift={}), theta0, np.array([])
    t0 = time.time()
    # x_scale="jac" scales each parameter by its Jacobian column, so masses, spin and coefficients are comparable
    sol = least_squares(res, x0, method="trf", x_scale="jac", diff_step=steps,
                        max_nfev=MAX_NFEV * (x0.size + 1), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    theta, c = split(sol.x)
    record = dict(start=start, final=summary(sol.fun), nfev=int(sol.nfev), status=sol.message,
                  seconds=time.time() - t0, coeffs=list(map(float, c)), theta=theta,
                  shift={n: float(theta[n] - P.inj[n]) for n in pnames})
    return record, theta, c


def log_fit(tag, out):
    s, f = out["start"], out["final"]
    print(f"[{tag}] rms dPhi_phi {s['rms_phi']:.4g} -> {f['rms_phi']:.4g}  rms dPhi_r {s['rms_r']:.4g} -> "
          f"{f['rms_r']:.4g}  end ({f['end_phi']:+.4g}, {f['end_r']:+.4g}) rad  nfev={out['nfev']}  "
          f"{out.get('seconds', 0):.0f} s", flush=True)
    if out["coeffs"]:
        print("    coeffs: " + ", ".join(f"{v:+.6g}" for v in out["coeffs"]), flush=True)
    if out["shift"]:
        print("    shift : " + ", ".join(f"{k}={v:+.4g}" for k, v in out["shift"].items()), flush=True)


def expected_coeffs(grid, point, form):
    """The rate-fit coefficients along the injected track (forms_v3.fit); empty for plain 0PA."""
    if form is None:
        return np.array([])
    tr = V.load_track(grid, point)
    v, S, target = V.track_inputs(tr, need_0pa=form[0] == "0pa")
    return V.fit(form, S[form[0]], v, target)[0]


def run(grid, point, form_name):
    """Both fits at one point; the free fit starts from the at_injection coefficients."""
    P = Problem(grid, point, form_name, V.make_forms())
    path = V.RES / f"phase_fit_{grid}_idx{point}_{form_name}.json"
    seed = expected_coeffs(grid, point, P.form)
    data = dict(grid=grid, point=point, form=form_name, injection=P.inj, n_t=N_T, seed=list(map(float, seed)))
    print(f"{grid} idx{point} {form_name}: injection {P.inj}\n  seed {data['seed']}", flush=True)
    for tag, free in (("at_injection", False), ("free", True)):
        out, _, c = fit(P, P.inj, seed, free_phys=free)
        data[tag] = out
        log_fit(tag, out)
        V.RES.mkdir(exist_ok=True)
        path.write_text(json.dumps(data, indent=1))
        seed = c                                        # the next fit starts from these coefficients
    print(f"wrote {path}  ({P.n_eval} trajectories)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True, choices=("EMRI", "IMRI"))
    ap.add_argument("--point", required=True)
    ap.add_argument("--form", required=True, choices=FORMS)
    args = ap.parse_args()
    V.branch_check()
    run(args.grid, args.point, args.form)


if __name__ == "__main__":
    main()
