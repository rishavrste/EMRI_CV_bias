"""CPU phase fit (phase_fit_v3) of the 4-parameter forms from the roundtable (roundtable_new_deviation.md, 2026-12-05).

Forms (v = p^-1/2, X0 = the template's own 0PA rate, v* = 0.35 fixed, rates in the order pdot, edot, Omega_phi, Omega_r):

    TK4   X += eta X0 (c_X v + K v^4), c_Omphi = c_Omr = c_Om              coefficients (c_p, c_e, c_Om, K)
    HYB4  pdot += eta pdot0 c_p F5,  edot += eta edot0 c_e F5,
          Omega_{phi,r} += eta Omega0 [c_Om v cos(beta) + c_p (v^5/v*^4) sin(beta)],
          F5 = v cos(beta) + (v^5/v*^4) sin(beta)                            coefficients (c_p, c_e, c_Om, beta)
    FF4   pdot, edot += eta X0 c_X F4;  Omega_{phi,r} += eta Omega0 c_Om G6,
          F4 = v cos(beta) + (v^4/v*^3) sin(beta),  G6 = v cos(beta) + (v^6/v*^5) sin(beta)
    SOL1  as FF4 with G6 -> F4 (one shared shape)

Per point: the expected coefficients from the rate fit along the injected track (beta on a grid, best beta), then
phase_fit_v3's two fits: at_injection (coefficients only) and free (coefficients + m1, m2, a, p0, e0, phases).
"0PA" runs plain phase_fit_v3 with no deviation. -> results/phase_fit_{grid}_idx{p}_{form}.json (same layout).

Run:  python phase_fit_form4.py --grid EMRI --point 4 --form HYB4
SuperKludge_r: any branch whose 0PA and 1PA rates equal PN_v_3's (flux.py's own deviation is switched off here).
"""
import argparse
import json
import subprocess

import numpy as np

import forms_v3 as V
import phase_fit_v3 as PF

VS = 0.35
BETAS = np.linspace(-np.pi / 2, np.pi / 2, 181)
BRANCHES = V.BRANCHES + ("1PA_rel_4", "rel_5")      # 1PA_rel_4 differs from PN_v_3 only in its deviation
FORMS = ("0PA", "TK4", "HYB4", "FF4", "SOL1")


def mix(v, b, k):
    """v cos(b) + (v^k / v*^(k-1)) sin(b)."""
    return v * np.cos(b) + v ** k / VS ** (k - 1) * np.sin(b)


def rate_terms(form, v, c):
    """Relative corrections (4, len(v)) multiplying eta X0, for coefficients c."""
    v = np.asarray(v, dtype=float)
    if form == "TK4":
        cp, ce, co, K = c
        return np.array([cp * v, ce * v, co * v, co * v]) + K * v ** 4
    cp, ce, co, b = c
    if form == "HYB4":
        F5 = mix(v, b, 5)
        om = co * v * np.cos(b) + cp * v ** 5 / VS ** 4 * np.sin(b)
        return np.array([cp * F5, ce * F5, om, om])
    F = mix(v, b, 4)
    G = mix(v, b, 6) if form == "FF4" else F
    return np.array([cp * F, ce * F, co * G, co * G])


def expected(form, grid, point):
    """Rate-fit coefficients along the injected track (forms_v3.fit weighting); beta by grid search."""
    tr = V.load_track(grid, point)
    v, S, target = V.track_inputs(tr, need_0pa=True)
    S = S["0pa"]
    w = 1 / np.sqrt(np.mean(target ** 2, axis=1, keepdims=True))

    def solve(cols):
        A = np.array([(col * w).ravel() for col in cols]).T
        x = np.linalg.lstsq(A, (target * w).ravel(), rcond=None)[0]
        rem = target - np.einsum("k,kcn->cn", x, np.array(cols))
        return x, float(np.max(np.sqrt(np.mean(rem ** 2, 1) / np.mean(target ** 2, 1))))

    if form == "TK4":
        x, rel = solve([S * rate_terms(form, v, e) for e in np.eye(4)])
        return x, rel
    best = None
    for b in BETAS:          # linear in (c_p, c_e, c_Om) at fixed beta, except HYB4's c_p also sets the Omega v^5 term
        x, rel = solve([S * rate_terms(form, v, [*e, b]) for e in np.eye(3)])
        if best is None or rel < best[1]:
            best = (np.array([*x, b]), rel)
    return best


def form_flux(form):
    """SuperKludgeFlux with flux.py's own deviation off and `form` added, coefficients from additional_args[5:9]."""
    from few.trajectory.ode.flux import SuperKludgeFlux

    class FormFlux(SuperKludgeFlux):
        V0 = None

        def add_fixed_parameters(self, m1, m2, a, additional_args=None):
            super().add_fixed_parameters(m1, m2, a, additional_args)
            on = len(additional_args) > 4 and bool(additional_args[4])
            self.form_c = np.array([float(additional_args[5 + j]) if on else 0.0 for j in range(4)])

        def deviation_terms(self, *args):
            return np.zeros(4)

        def modify_rhs(self, ydot, y, **kwargs):
            zero_pa = ydot[list(V.SLOTS)].copy()             # 0PA rates (the template has 1PA off)
            super().modify_rhs(ydot, y, **kwargs)
            if not self.deviation_included:
                return
            v = float(y[0]) ** -0.5
            ydot[list(V.SLOTS)] += self.massratio * zero_pa * rate_terms(form, np.array([v]), self.form_c)[:, 0]

    FormFlux.__name__ = "SuperKludgeFlux"                    # EMRIInspiral keys its SuperKludge set-up on this name
    return FormFlux


def run(grid, point, form):
    from few.trajectory.inspiral import EMRIInspiral
    path = V.RES / f"phase_fit_{grid}_idx{point}_{form}.json"
    if form == "0PA":
        P = PF.Problem(grid, point, "0PA", {})
        seed, rel = np.array([]), 1.0
    else:
        P = PF.Problem(grid, point, form, {form: ("0pa", [None] * 4)})   # n_c = 4: deviation switched on
        P.flux = form_flux(form)
        P.traj = EMRIInspiral(func=P.flux)
        seed, rel = expected(form, grid, point)
    data = dict(grid=grid, point=point, form=form, v_star=VS, injection=P.inj, n_t=PF.N_T,
                seed=list(map(float, seed)), seed_rate_rel=rel)
    print(f"{grid} idx{point} {form}: seed {data['seed']} (rate remainder {rel:.4f})", flush=True)
    fits = (("free", True),) if form == "0PA" else (("at_injection", False), ("free", True))
    for tag, free in fits:
        out, _, c = PF.fit(P, P.inj, seed, free_phys=free)
        data[tag] = out
        PF.log_fit(f"{grid} idx{point} {form} {tag}", out)
        path.write_text(json.dumps(data, indent=1))
        seed = c
    print(f"wrote {path}  ({P.n_eval} trajectories)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True, choices=("EMRI", "IMRI"))
    ap.add_argument("--point", required=True)
    ap.add_argument("--form", required=True, choices=FORMS)
    args = ap.parse_args()
    branch = subprocess.run(["git", "-C", str(V.SUPERKLUDGE), "branch", "--show-current"],
                            capture_output=True, text=True).stdout.strip()
    if branch not in BRANCHES:
        raise SystemExit(f"SuperKludge_r is on {branch!r}, need one of {BRANCHES}")
    run(args.grid, args.point, args.form)


if __name__ == "__main__":
    main()
