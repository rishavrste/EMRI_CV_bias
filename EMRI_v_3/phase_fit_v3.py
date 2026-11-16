"""CPU proxy for the absolute bias of the forms_v3 deviations (SuperKludge_r branch PN_v_3).

Residual r = [Phi_phi^1PA - Phi_phi, Phi_r^1PA - Phi_r] at N_T times over the signal's span, against the 1PA
trajectory at the injection (same as check_models/phase_fit.py):
    (i)  at_injection : physical parameters at the injection, only the deviation coefficients fitted, seeded from the
                        expected coefficients (forms_v3.fit, the 1PA rate fit along the track).
    (ii) free         : coefficients and m1, m2, a, p0, e0, Phi_phi0, Phi_r0 fitted, seeded from (i).
                        The parameter shifts are the bias proxy (phases only, no noise weighting: a ranking).
Forms: 0PA (no coefficients), B (4), REL5_1 (5), REL5_1S and REL5_1S2 (5, shifted by v0 = p0^-1/2 of the trial
point, so they move with the fitted p0), REL5_3, REL5_2v (5), REL6 (6), REL8_1 (8) and REL5_4_new (5) (forms_v3.py). The coefficients travel in
the PN_v_3 deviation slots additional_args[5:10]; slot_flux() replaces flux.py's own deviation by the form's. A form
with more than five (REL6, REL8_1) passes the rest as SlotFlux.EXTRA, set before each trajectory (flux.py is not changed).
    -> results/phase_fit_{grid}_idx{p}_{form}.json (rewritten after each fit)
Run:  python phase_fit_v3.py --grid EMRI --point 4 --form REL5_1 > logs/phase_fit_EMRI_idx4_REL5_1.log

Reading order: Problem (the residual) -> fit (one least_squares call) -> run (seed, then the two stages).
"""
import argparse
import json
import time

import numpy as np
from scipy.optimize import least_squares

import forms_v3 as V

FORMS = ("0PA", "B", "REL5_1", "REL5_1S", "REL5_1S2", "REL5_3", "REL6", "REL5_2v", "REL8_1", "REL5_4_new",
         "LEAD5_3", "LEAD6_3", "LEAD8_3")
PHYS_FREE = ["m1", "m2", "a", "p0", "e0", "Phi_phi0", "Phi_r0"]   # physical parameters freed in the "free" stage
N_T = 400                          # number of comparison times (residual length = 2 N_T: Phi_phi and Phi_r)
T_FRACTION = 0.99                  # compare up to this fraction of the signal's end (keeps clear of the plunge)
MAX_NFEV = 60                      # per least_squares call, in units of (n_params + 1) evaluations
FAIL = 1e3                         # residual when a trial trajectory ends before the last comparison time
STEP = dict(m1=1e-8, m2=1e-7, a=1e-6, p0=1e-7, e0=1e-6, Phi_phi0=1e-5, Phi_r0=1e-5)   # relative, scipy convention
COEFF_STEP = 1e-4                  # relative finite-difference step of the deviation coefficients
N_SLOTS = 5                        # deviation slots in flux.py: additional_args[5:10]


# --- template ---------------------------------------------------------------------------------
def slot_flux(form):
    """SuperKludgeFlux whose deviation is `form`, coefficients read from additional_args[5:5+n] (dev_c)."""
    from few.trajectory.ode.flux import SuperKludgeFlux
    kind, n = form[0], len(form[1])          # kind: "0pa" (relative to the 0PA rate) or "lead" (leading 1PA shape)

    class SlotFlux(SuperKludgeFlux):
        V0 = None                                             # v0 = p0^-1/2 of the current trial (shifted forms)
        EXTRA = np.zeros(max(n - N_SLOTS, 0))                 # coefficients beyond the five slots

        def deviation_terms(self, *args):                    # switch off flux.py's own deviation
            return np.zeros(4)

        def modify_rhs(self, ydot, y, **kwargs):
            # ydot on entry = the 0PA rhs at (p, e). Keep a copy of pdot, edot, Omega_phi, Omega_r: this is X_0PA.
            base = ydot[list(V.SLOTS)].copy()                 # 0PA rates (evolve_1PA = 0 for the template)
            super().modify_rhs(ydot, y, **kwargs)             # flux.py's own additions (its deviation is zero above)
            if not self.deviation_included:
                return
            p, e = float(y[0]), float(y[1])
            S = V.lead_shapes(p, e) if kind == "lead" else base                # the shape S_X the form multiplies
            g = V.design(form, np.array([p ** -0.5]), SlotFlux.V0)[..., 0]    # (n, 4): g_kX(v) at this v = p^-1/2
            c = np.concatenate([np.asarray(self.dev_c[:min(n, N_SLOTS)], dtype=float), SlotFlux.EXTRA])
            # X += eta * S_X * sum_k c_k g_kX(v); for REL5_1: eta * X_0PA * (c_X v + K v^4)
            ydot[list(V.SLOTS)] += self.massratio * S * (c @ g)

    SlotFlux.__name__ = "SuperKludgeFlux"     # EMRIInspiral keys its SuperKludge set-up on this name
    return SlotFlux


class Problem:
    """Phase residual of one form against the 1PA signal of one grid point."""

    def __init__(self, grid, point, form_name, forms):
        from few.trajectory.inspiral import EMRIInspiral
        from few.trajectory.ode.flux import SuperKludgeFlux
        self.inj = V.injection(grid, point)                   # injected m1, m2, a, p0, e0, phases, chi2, T
        self.form = forms.get(form_name)                      # None for "0PA" (no deviation)
        self.n_c = 0 if self.form is None else len(self.form[1])
        self.flux = SuperKludgeFlux if self.form is None else slot_flux(self.form)
        self.traj = EMRIInspiral(func=self.flux)              # template trajectory: 0PA + deviation
        # signal: plain SuperKludge with 1PA on (additional_args = [chi2, evolve_1PA=1, 0, 0, deviation off, slots])
        sig_traj = EMRIInspiral(func=SuperKludgeFlux)
        args = [self.inj["chi2"], 1, 0, 0, 0] + [0.0] * N_SLOTS
        t_end = sig_traj(*self.masses(self.inj), *args, **self.kw(self.inj))[0][-1]
        self.t = np.linspace(0.0, T_FRACTION * t_end, N_T)    # fixed comparison times for every trial
        out = sig_traj(*self.masses(self.inj), *args, **self.kw(self.inj), upsample=True, new_t=self.t)
        self.sig = np.concatenate([out[4], out[6]])           # [Phi_phi(t_i), Phi_r(t_i)] of the 1PA signal
        self.n_eval = 0

    @staticmethod
    def masses(theta):
        """Positional arguments of the trajectory: m1, m2, a, p0, e0, x0 = 1 (equatorial)."""
        return theta["m1"], theta["m2"], theta["a"], theta["p0"], theta["e0"], 1.0

    def kw(self, theta):
        return dict(Phi_phi0=theta["Phi_phi0"], Phi_r0=theta["Phi_r0"], T=self.inj["T"], dt=10.0)

    def residual(self, theta, coeffs):
        """Signal minus template phases at self.t; theta: the physical parameters, coeffs: the form's coefficients."""
        self.n_eval += 1
        # pad to the five flux.py slots; template: evolve_1PA = 0, deviation on if the form has coefficients
        c = list(coeffs[:N_SLOTS]) + [0.0] * (N_SLOTS - min(len(coeffs), N_SLOTS))
        args = [self.inj["chi2"], 0, 0, 0, int(self.n_c > 0), *c]
        self.flux.V0 = theta["p0"] ** -0.5
        if self.n_c > N_SLOTS:
            self.flux.EXTRA = np.asarray(coeffs[N_SLOTS:], dtype=float)
        try:
            # first a plain run to find where this trial plunges: if before the last comparison time, it is a wall
            t_end = self.traj(*self.masses(theta), *args, **self.kw(theta))[0][-1]
            if t_end < self.t[-1] * (1 - 1e-9):
                return np.full(self.sig.size, FAIL)
            out = self.traj(*self.masses(theta), *args, **self.kw(theta), upsample=True, new_t=self.t)
        except Exception:                                     # noqa: BLE001  invalid trial point
            return np.full(self.sig.size, FAIL)
        return self.sig - np.concatenate([out[4], out[6]])


# --- fits -------------------------------------------------------------------------------------
def summary(r):
    """rms and final value of the Phi_phi and Phi_r halves of a residual."""
    phi, rr = np.split(r, 2)
    return dict(rms_phi=float(np.sqrt(np.mean(phi ** 2))), rms_r=float(np.sqrt(np.mean(rr ** 2))),
                end_phi=float(phi[-1]), end_r=float(rr[-1]))


def fit(P, theta0, c0, free_phys):
    """One least_squares fit of |residual|^2 from (theta0, c0). free_phys=False: coefficients only (physical
    parameters held at theta0); True: the PHYS_FREE parameters too. Returns (record, theta, coefficients)."""
    pnames = PHYS_FREE if free_phys else []
    x0 = np.array([theta0[n] for n in pnames] + list(c0))          # x = [free physical parameters, coefficients]
    steps = np.array([STEP[n] for n in pnames] + [COEFF_STEP] * len(c0))

    def split(x):
        """x -> (full theta dict with the free entries replaced, coefficients)."""
        return dict(theta0, **dict(zip(pnames, x[:len(pnames)]))), x[len(pnames):]

    def res(x):
        return P.residual(*split(x))

    start = summary(res(x0))
    if x0.size == 0:                                               # 0PA at the injection: nothing to fit
        return dict(start=start, final=start, nfev=1, coeffs=[], shift={}), theta0, np.array([])
    t0 = time.time()
    # trust-region reflective; x_scale="jac" rescales each parameter by its Jacobian column norm (parameters differ
    # by orders of magnitude); tolerances are tight, so the evaluation cap MAX_NFEV usually ends the fit
    sol = least_squares(res, x0, method="trf", x_scale="jac", diff_step=steps,
                        max_nfev=MAX_NFEV * (x0.size + 1), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    theta, c = split(sol.x)
    return dict(start=start, final=summary(sol.fun), nfev=int(sol.nfev), status=sol.message,
                seconds=time.time() - t0, coeffs=list(map(float, c)), theta=theta,
                shift={n: float(theta[n] - P.inj[n]) for n in pnames}), theta, c   # shift = best fit - injection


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
    """The form's coefficients from the 1PA rate fit along the injected track (forms_v3.fit)."""
    if form is None:
        return np.array([])
    tr = V.load_track(grid, point)                                       # the injected 1PA track p(t), e(t)
    v, S, target = V.track_inputs(tr, need_0pa=form[0] == "0pa")         # v, shapes S_X, 1PA rates along it
    return V.fit(form, S[form[0]], v, target)[0]


def run(grid, point, form_name):
    """Seed from the rate fit, then (i) at_injection and (ii) free, each seeded from the previous coefficients."""
    forms = V.make_forms({})
    P = Problem(grid, point, form_name, forms)
    path = V.RES / f"phase_fit_{grid}_idx{point}_{form_name}.json"
    seed = expected_coeffs(grid, point, P.form)
    data = dict(grid=grid, point=point, form=form_name, injection=P.inj, n_t=N_T, seed=list(map(float, seed)))
    print(f"{grid} idx{point} {form_name}: injection {P.inj}\n  seed {data['seed']}", flush=True)
    for tag, free in (("at_injection", False), ("free", True)):
        out, _, c = fit(P, P.inj, seed, free_phys=free)              # both stages start at the injection
        data[tag] = out
        log_fit(tag, out)
        V.RES.mkdir(exist_ok=True)
        path.write_text(json.dumps(data, indent=1))                    # written after each stage
        seed = c                                                       # stage (ii) starts from stage (i)'s c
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
