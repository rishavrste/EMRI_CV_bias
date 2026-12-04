"""CPU phase fit at one IMRI grid point: 2PA signal against a 1PA template, with and without the 1PA-relative
rel_4 deviation. A cheap proxy for the bias, as EMRI_v_3/phase_fit_v3.py one order down.

Signal and template (SuperKludge_r @ 1PA_rel_4, few/trajectory/ode/flux.py, used as it is)
-----------------------------------------------------------------------------------------
    signal    SuperKludge 1PA + 2PA at the injection, no deviation:     flags (1PA, primary, 2PA) = (1, 0, 1)
    template  SuperKludge 1PA, flags (1, 0, 0), optionally with flux.py's deviation (slots 5-8):
                  X += eta * X_1PA(p, e) * c_X * v,   X = pdot, edot, Omega_phi, Omega_r,   v = p^-1/2
              X_1PA = eta * pdot1PA(a, p, e, chi2) etc., the template's own 1PA correction.

Only the orbital phases are compared, Phi_phi and Phi_r, at N_T times evenly spaced up to 99% of the signal's span.
The residual is [Phi_phi, Phi_r]_signal - [Phi_phi, Phi_r]_template, and scipy's least_squares minimises its sum of
squares. No waveform, detector or noise weighting: it ranks the template and gives starting points, it is not a
likelihood.

Three fits per point, one after the other
-----------------------------------------
    1pa           no deviation; PHYS_FREE move from the injection. The reference bias b_1PA for r.
    at_injection  deviation on; PHYS_FREE held at the injection, only c_p, c_e, c_Omphi, c_Omr move.
                  Start: the rate fit of the 2PA correction along the signal track (rate_fit_coeffs).
    free          deviation on; PHYS_FREE and the four coefficients move. Start: the at_injection fit.

PHYS_FREE includes the secondary spin chi2 (user, 2026-11-30): it enters both the 1PA and the 2PA terms.

-> results/phase_fit_IMRI_idx{p}.json, rewritten after each fit.
Run:  python phase_fit.py --point 4 > logs/phase_fit_IMRI_idx4.log
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SK_FILES = Path("/scratch/e1583490/SK_files")            # overlap.py: the grid's signal table
SUPERKLUDGE = Path("/home/svu/e1583490/packages_to_install/SuperKludge_r")
SUPERKLUDGE_BRANCH = "1PA_rel_4"                          # flux.py with the 1PA-relative deviation
GRID = "IMRI"

DEV_SLOTS = ["c_p", "c_e", "c_Omphi", "c_Omr"]           # flux.py additional_args[5:9]
SLOTS = (0, 1, 3, 5)                                      # ydot indices of pdot, edot, Omega_phi, Omega_r
PHYS_FREE = ["m1", "m2", "a", "p0", "e0", "Phi_phi0", "Phi_r0", "chi2"]
SIGNAL_FLAGS = (1, 0, 1)                                  # (evolve_1PA, evolve_primary, evolve_2PA)
TEMPLATE_FLAGS = (1, 0, 0)
DT = 10.0                                                 # trajectory output cadence [s], as the IMRI grid
N_T = 400                                                 # comparison times
T_FRACTION = 0.99                                         # stop comparing a little before the signal plunges
MAX_NFEV = 60                                             # residual evaluations per fit, times (n_params + 1)
FAIL = 1e3                                                # residual of a trial that plunges early (acts as a wall)
# finite-difference steps for the Jacobian, relative to the parameter value
STEP = dict(m1=1e-8, m2=1e-7, a=1e-6, p0=1e-7, e0=1e-6, Phi_phi0=1e-5, Phi_r0=1e-5, chi2=1e-5)
COEFF_STEP = 1e-4


# ------------------------------------------------------------------------------------------------------------
# Set-up
# ------------------------------------------------------------------------------------------------------------
def branch_check():
    """Stop unless SuperKludge_r (the editable few install) is on SUPERKLUDGE_BRANCH."""
    br = subprocess.run(["git", "-C", str(SUPERKLUDGE), "branch", "--show-current"],
                        capture_output=True, text=True).stdout.strip()
    if br != SUPERKLUDGE_BRANCH:
        sys.exit(f"SuperKludge_r is on {br!r}, need {SUPERKLUDGE_BRANCH!r}")
    print(f"SuperKludge_r branch: {br}", flush=True)


def injection(point):
    """The injected parameters of a grid point, from the SK_files signal table."""
    sys.path.insert(0, str(SK_FILES))
    import overlap as ovl
    row = ovl.signal_array(GRID)[int(point)]
    return {n: float(row[ovl.COL[n]]) for n in ("m1", "m2", "a", "p0", "e0", "Phi_phi0", "Phi_r0", "chi2", "T")}


def flux_args(theta, flags, coeffs):
    """flux.py additional_args: [chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included, c_p, c_e,
    c_Omphi, c_Omr]. coeffs = None switches the deviation off."""
    on = coeffs is not None
    return [theta["chi2"], *flags, int(on), *(list(map(float, coeffs)) if on else [0.0] * len(DEV_SLOTS))]


# ------------------------------------------------------------------------------------------------------------
# The residual
# ------------------------------------------------------------------------------------------------------------
class Problem:
    """Phase residual of the 1PA template against the 2PA signal at one grid point.

    The signal phases are computed once, at the fixed times self.t. residual(theta, coeffs) then costs one
    template trajectory (two, counting the run that finds the plunge time)."""

    def __init__(self, point):
        from few.trajectory.inspiral import EMRIInspiral
        from few.trajectory.ode.flux import SuperKludgeFlux
        self.inj = injection(point)
        self.traj = EMRIInspiral(func=SuperKludgeFlux)
        args = flux_args(self.inj, SIGNAL_FLAGS, None)
        t_end = self.traj(*self.orbit(self.inj), *args, **self.kw(self.inj))[0][-1]
        self.t = np.linspace(0.0, T_FRACTION * t_end, N_T)
        out = self.traj(*self.orbit(self.inj), *args, **self.kw(self.inj), upsample=True, new_t=self.t)
        self.sig = np.concatenate([out[4], out[6]])         # [Phi_phi(t), Phi_r(t)]
        self.sig_track = (out[1], out[2])                    # p(t), e(t) of the signal, for the rate fit
        self.n_eval = 0

    @staticmethod
    def orbit(theta):
        """The positional trajectory arguments m1, m2, a, p0, e0, x0 (x0 = 1: equatorial prograde)."""
        return theta["m1"], theta["m2"], theta["a"], theta["p0"], theta["e0"], 1.0

    def kw(self, theta):
        return dict(Phi_phi0=theta["Phi_phi0"], Phi_r0=theta["Phi_r0"], T=self.inj["T"], dt=DT)

    def residual(self, theta, coeffs):
        """[Phi_phi, Phi_r] of the signal minus the template at self.t; coeffs = None is the plain 1PA template.
        FAIL everywhere if the trial plunges before the last comparison time or the trajectory fails."""
        self.n_eval += 1
        args = flux_args(theta, TEMPLATE_FLAGS, coeffs)
        try:
            t_end = self.traj(*self.orbit(theta), *args, **self.kw(theta))[0][-1]
            if t_end < self.t[-1] * (1 - 1e-9):
                return np.full(self.sig.size, FAIL)
            out = self.traj(*self.orbit(theta), *args, **self.kw(theta), upsample=True, new_t=self.t)
        except Exception:                                    # noqa: BLE001  an invalid trial point
            return np.full(self.sig.size, FAIL)
        return self.sig - np.concatenate([out[4], out[6]])


def rate_fit_coeffs(P):
    """Starting coefficients: per rate X, the least-squares c_X with  eta X_1PA c_X v ~ X_2PA  along the signal's
    (p(t), e(t)) track, X_2PA = eta^2 X2PA(a, p, e, chi2) the 2PA correction the template lacks."""
    from few.trajectory.ode.flux import SuperKludgeFlux
    from few.trajectory.ode.SKequatorialfluxes import pdot2PA, edot2PA, OmegaPhi2PA, Omegar2PA
    inj = P.inj
    f = SuperKludgeFlux()
    f.add_fixed_parameters(inj["m1"], inj["m2"], inj["a"], additional_args=flux_args(inj, TEMPLATE_FLAGS, None))
    eta = f.massratio
    p, e = P.sig_track
    basis = np.array([eta * f.corrections_1pa(inj["a"], pi, ei) * pi ** -0.5 for pi, ei in zip(p, e)])
    target = np.array([eta ** 2 * np.array([g(inj["a"], pi, ei, inj["chi2"])
                                            for g in (pdot2PA, edot2PA, OmegaPhi2PA, Omegar2PA)])
                       for pi, ei in zip(p, e)])
    return np.sum(basis * target, axis=0) / np.sum(basis ** 2, axis=0)


def summary(r):
    """rms and final value of the Phi_phi and Phi_r halves of a residual."""
    phi, rr = np.split(r, 2)
    return dict(rms_phi=float(np.sqrt(np.mean(phi ** 2))), rms_r=float(np.sqrt(np.mean(rr ** 2))),
                end_phi=float(phi[-1]), end_r=float(rr[-1]))


# ------------------------------------------------------------------------------------------------------------
# The fits
# ------------------------------------------------------------------------------------------------------------
def fit(P, theta0, c0, free_phys):
    """Minimise |residual|^2 from (theta0, c0). c0 = None: plain 1PA template, no coefficients. With free_phys the
    PHYS_FREE parameters move. Returns the record, the fitted theta and the fitted coefficients (or None)."""
    pnames = PHYS_FREE if free_phys else []
    nc = 0 if c0 is None else len(c0)
    # least_squares works on one flat vector x = [free physical parameters..., coefficients...]
    x0 = np.array([theta0[n] for n in pnames] + ([] if c0 is None else list(c0)), dtype=float)
    steps = np.array([STEP[n] for n in pnames] + [COEFF_STEP] * nc)

    def split(x):
        """x -> (full theta dict, coefficients or None)."""
        return dict(theta0, **dict(zip(pnames, x[:len(pnames)]))), (x[len(pnames):] if nc else None)

    def res(x):
        return P.residual(*split(x))

    start = summary(res(x0))
    t0 = time.time()
    # x_scale="jac" scales each parameter by its Jacobian column, so masses, spins and coefficients are comparable
    sol = least_squares(res, x0, method="trf", x_scale="jac", diff_step=steps,
                        max_nfev=MAX_NFEV * (x0.size + 1), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    theta, c = split(sol.x)
    record = dict(start=start, final=summary(sol.fun), nfev=int(sol.nfev), status=sol.message,
                  seconds=time.time() - t0, coeffs=[] if c is None else list(map(float, c)), theta=theta,
                  shift={n: float(theta[n] - P.inj[n]) for n in pnames})
    return record, theta, c


def log_fit(tag, out):
    s, f = out["start"], out["final"]
    print(f"[{tag}] rms dPhi_phi {s['rms_phi']:.4g} -> {f['rms_phi']:.4g}  rms dPhi_r {s['rms_r']:.4g} -> "
          f"{f['rms_r']:.4g}  end ({f['end_phi']:+.4g}, {f['end_r']:+.4g}) rad  nfev={out['nfev']}  "
          f"{out['seconds']:.0f} s", flush=True)
    if out["coeffs"]:
        print("    coeffs: " + ", ".join(f"{k}={v:+.6g}" for k, v in zip(DEV_SLOTS, out["coeffs"])), flush=True)
    if out["shift"]:
        print("    shift : " + ", ".join(f"{k}={v:+.4g}" for k, v in out["shift"].items()), flush=True)


def run(point):
    """The three fits at one point, each written to the JSON as it finishes."""
    P = Problem(point)
    path = RES / f"phase_fit_{GRID}_idx{point}.json"
    seed = rate_fit_coeffs(P)
    data = dict(grid=GRID, point=point, injection=P.inj, n_t=N_T, dev_slots=DEV_SLOTS, phys_free=PHYS_FREE,
                seed=list(map(float, seed)))
    print(f"{GRID} idx{point}: injection {P.inj}\n  rate-fit seed {data['seed']}", flush=True)
    RES.mkdir(exist_ok=True)
    plan = (("1pa", None, True), ("at_injection", seed, False), ("free", None, True))
    for tag, c0, free in plan:
        if tag == "free":
            c0 = np.asarray(data["at_injection"]["coeffs"])   # start from the at_injection coefficients
        out, _, _ = fit(P, P.inj, c0, free_phys=free)
        data[tag] = out
        log_fit(tag, out)
        path.write_text(json.dumps(data, indent=1))
    print(f"wrote {path}  ({P.n_eval} trajectories)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--point", required=True)
    args = ap.parse_args()
    branch_check()
    run(args.point)


if __name__ == "__main__":
    main()
