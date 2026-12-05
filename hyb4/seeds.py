"""CPU seeds of the LM: HYB4 coefficients (and, with SEED_FREE_FIT, intrinsic parameters) fitted to the 1PA phases.

Per point:
    1. rate fit   along the injected 1PA track (N_TRACK times, uniform in t), scan beta on BETAS; at each beta,
                  weighted least squares of X_0PA * basis(v, beta) against the SuperKludge 1PA functions X_1PA
                  (eta cancels), each rate weighted by 1 / its rms so the four count equally. Keep the beta with
                  the smallest maximum relative remainder over the four rates -> the expected coefficients.
    2. phase fit  at the injection (physical parameters held there), from the rate-fit coefficients: least squares of
                  [Phi_phi, Phi_r]_1PA - [Phi_phi, Phi_r]_HYB4 over all 4 coefficients (c_p, c_e, c_Om, beta) at N_T
                  times up to T_FRACTION of the signal's span, integrating SuperKludgeFlux with the HYB4 override.
    3. free fit   only if config.SEED_FREE_FIT: the same phase fit from step 2's result, with m1, m2, a, p0, e0,
                  Phi_phi0 and Phi_r0 free as well (11 parameters total: FREE_PHYS + 4 coefficients). The sky angles
                  stay at the injection.
    -> results/seeds/seed_{label}.json  {9 physical, c_p, c_e, c_Om, beta, diagnostics}

run_point.py calls seed_point() for a point whose seed is not on disk yet, before its LM. Seeds only, on a CPU:
    python run_point.py --points 0 1 ... --seed-only
"""
import time

import numpy as np
from scipy.optimize import least_squares

import config as C
from .deviation import SLOTS, basis, relative

N_TRACK = 1000               # rate-fit samples along the 1PA track
N_T = 400                    # phase-fit comparison times
T_FRACTION = 0.99            # stop comparing a little before the signal plunges
MAX_NFEV = 60                # residual evaluations allowed, times (number of parameters + 1)
FAIL = 1e3                   # residual of a trial that plunges before the last comparison time (acts as a wall)
COEFF_STEP = 1e-4            # finite-difference step of the coefficients (least_squares diff_step)
BETAS = np.linspace(-np.pi / 2, np.pi / 2, 181)  # rate-fit scan grid for beta (1-degree steps)
# free fit: the physical parameters that move, and their finite-difference steps (relative to the value)
FREE_PHYS = ("m1", "m2", "a", "p0", "e0", "Phi_phi0", "Phi_r0")
STEP = dict(m1=1e-8, m2=1e-7, a=1e-6, p0=1e-7, e0=1e-6, Phi_phi0=1e-5, Phi_r0=1e-5)


def seed_file(point):
    return C.OUT_ROOT / "seeds" / f"seed_{C.point_label(point)}.json"


def injection(point):
    row = C.signal_row(point)
    return {n: float(row[C.COL[n]]) for n in ("m1", "m2", "a", "p0", "e0", "Phi_phi0", "Phi_r0", "chi2", "T")}


class Phases:
    """Orbital phases of the 1PA signal and of the 0PA + HYB4 template at one point (CPU trajectories)."""

    def __init__(self, inj):
        from few.trajectory.inspiral import EMRIInspiral
        from few.trajectory.ode.flux import SuperKludgeFlux
        self.inj = inj
        self.traj = EMRIInspiral(func=SuperKludgeFlux)
        self.m = (inj["m1"], inj["m2"], inj["a"], inj["p0"], inj["e0"], 1.0)
        self.kw = dict(Phi_phi0=inj["Phi_phi0"], Phi_r0=inj["Phi_r0"], T=inj["T"], dt=10.0)
        sig = self.args(1, None)
        t_end = self.traj(*self.m, *sig, **self.kw)[0][-1]
        self.t = np.linspace(0.0, T_FRACTION * t_end, N_T)
        out = self.traj(*self.m, *sig, **self.kw, upsample=True, new_t=self.t)
        self.sig = np.concatenate([out[4], out[6]])            # [Phi_phi(t), Phi_r(t)] of the 1PA signal
        self.n_eval = 0

    def args(self, evolve_1pa, c):
        """additional_args: [chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included, c_p, c_e, c_Om, beta]."""
        return [self.inj["chi2"], evolve_1pa, 0, 0, int(c is not None)] + list(c if c is not None else [0.0] * 4)

    def track(self):
        """(p, e) along the 1PA signal, N_TRACK times uniform in t."""
        sig = self.args(1, None)
        t_end = self.traj(*self.m, *sig, **self.kw)[0][-1]
        out = self.traj(*self.m, *sig, **self.kw, upsample=True, new_t=np.linspace(0.0, t_end, N_TRACK))
        return out[1], out[2]

    def residual(self, c, theta=None):
        """Phases of the signal minus the 0PA + HYB4 template (1PA off) at self.t; FAIL if it plunges too early.
        theta: {name: value} for some of FREE_PHYS (the free fit); the others stay at the injection."""
        self.n_eval += 1
        th = dict(self.inj, **(theta or {}))
        m = (th["m1"], th["m2"], th["a"], th["p0"], th["e0"], 1.0)
        kw = dict(self.kw, Phi_phi0=th["Phi_phi0"], Phi_r0=th["Phi_r0"])
        try:
            args = self.args(0, c)
            t_end = self.traj(*m, *args, **kw)[0][-1]
            if t_end < self.t[-1] * (1 - 1e-9):
                return np.full(self.sig.size, FAIL)
            out = self.traj(*m, *args, **kw, upsample=True, new_t=self.t)
        except Exception:                                       # noqa: BLE001  an invalid trial point
            return np.full(self.sig.size, FAIL)
        return self.sig - np.concatenate([out[4], out[6]])


def rates(inj, p, e):
    """The template's 0PA rates and the SuperKludge 1PA functions (pdot, edot, Omega_phi, Omega_r) along (p, e)."""
    from few.trajectory.ode.flux import SuperKludgeFlux
    from few.trajectory.ode.SKequatorialfluxes import OmegaPhi1PA, Omegar1PA, edot1PA, pdot1PA
    flux = SuperKludgeFlux()
    flux.add_fixed_parameters(inj["m1"], inj["m2"], inj["a"], [inj["chi2"], 0, 0, 0, 0])   # 1PA off, deviation off
    zero_pa = np.array([flux(np.array([pi, ei, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])).copy() for pi, ei in zip(p, e)])
    one_pa = np.array([[f(inj["a"], pi, ei, inj["chi2"]) for f in (pdot1PA, edot1PA, OmegaPhi1PA, Omegar1PA)]
                       for pi, ei in zip(p, e)])
    return zero_pa[:, list(SLOTS)].T, one_pa.T


def rate_fit(inj, p, e):
    """Expected coefficients (c_p, c_e, c_Om, beta) and, per rate, the relative rms of the 1PA rate left unexplained.
    Scans beta on BETAS; at each beta, weighted lstsq solves for the 3 linear amplitudes (c_p, c_e, c_Om), keeping the
    beta with the smallest maximum relative remainder across the four rates."""
    S, target = rates(inj, p, e)
    v = p ** -0.5
    rms_target = np.sqrt(np.mean(target ** 2, axis=1))
    w = 1.0 / rms_target[:, None]                                      # one weight per rate
    rhs = (target * w).ravel()
    best_c, best_rel, best_max = None, None, np.inf
    for beta in BETAS:
        cols = basis(v, beta) * S[None]                                # (3 amplitudes, 4 rates, n)
        A = (cols * w[None]).reshape(len(cols), -1).T
        amps = np.linalg.lstsq(A, rhs, rcond=None)[0]
        c = np.array([amps[0], amps[1], amps[2], float(beta)])
        rem = target - S * relative(v, c)
        rel = np.sqrt(np.mean(rem ** 2, axis=1)) / rms_target
        max_rel = float(rel.max())
        if max_rel < best_max:
            best_c, best_rel, best_max = c, rel, max_rel
    return best_c, best_rel


def phase_summary(r):
    phi, rr = np.split(r, 2)
    return dict(rms_phi=float(np.sqrt(np.mean(phi ** 2))), rms_r=float(np.sqrt(np.mean(rr ** 2))),
                end_phi=float(phi[-1]), end_r=float(rr[-1]))


def seed_point(point):
    inj = injection(point)
    ph = Phases(inj)
    c_rate, rel = rate_fit(inj, *ph.track())
    t0 = time.time()
    start = phase_summary(ph.residual(c_rate))
    # x_scale="jac" scales each coefficient by its Jacobian column
    sol = least_squares(ph.residual, c_rate, method="trf", x_scale="jac", diff_step=COEFF_STEP,
                        max_nfev=MAX_NFEV * (len(c_rate) + 1), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    final = phase_summary(sol.fun)
    print(f"[{C.point_label(point)}] rate fit {np.round(c_rate, 4).tolist()} (rate remainder max {rel.max():.4f}); "
          f"phase fit rms dPhi_phi {start['rms_phi']:.4g} -> {final['rms_phi']:.4g}, rms dPhi_r {start['rms_r']:.4g} "
          f"-> {final['rms_r']:.4g}, nfev {sol.nfev}, {time.time() - t0:.0f} s", flush=True)
    row = C.signal_row(point)
    seed = {n: float(row[C.COL[n]]) for n in C.PHYS}
    seed.update(dict(zip(C.DEV_SLOTS, map(float, sol.x))))
    diag = dict(rate_fit=list(map(float, c_rate)), rate_remainder=list(map(float, rel)), start=start,
                final=final, nfev=int(sol.nfev), status=sol.message)
    if C.SEED_FREE_FIT:
        seed, diag["free"] = free_phase_fit(ph, seed)
    seed["diagnostics"] = diag
    return seed


def free_phase_fit(ph, seed):
    """Step 3: the phase fit with FREE_PHYS and all 4 coefficients free (11 parameters), from the at-injection seed."""
    n = len(FREE_PHYS)
    x0 = np.array([seed[k] for k in FREE_PHYS] + [seed[k] for k in C.DEV_SLOTS])
    steps = np.array([STEP[k] for k in FREE_PHYS] + [COEFF_STEP] * len(C.DEV_SLOTS))

    def res(x):
        return ph.residual(x[n:], dict(zip(FREE_PHYS, x[:n])))

    t0 = time.time()
    start = phase_summary(res(x0))
    # x_scale="jac" puts masses, spin, phases and coefficients on a comparable footing
    sol = least_squares(res, x0, method="trf", x_scale="jac", diff_step=steps,
                        max_nfev=MAX_NFEV * (x0.size + 1), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    final = phase_summary(sol.fun)
    out = dict(seed, **dict(zip(FREE_PHYS, map(float, sol.x[:n]))), **dict(zip(C.DEV_SLOTS, map(float, sol.x[n:]))))
    shift = {k: out[k] - ph.inj[k] for k in FREE_PHYS}
    print(f"    free fit rms dPhi_phi {start['rms_phi']:.4g} -> {final['rms_phi']:.4g}, rms dPhi_r "
          f"{start['rms_r']:.4g} -> {final['rms_r']:.4g}, nfev {sol.nfev}, {time.time() - t0:.0f} s; shift "
          + ", ".join(f"{k}={v:+.4g}" for k, v in shift.items()), flush=True)
    return out, dict(start=start, final=final, nfev=int(sol.nfev), status=sol.message, shift=shift)
