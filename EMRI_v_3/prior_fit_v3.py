"""CPU proxy: free phase fit (phase_fit_v3.py) with a Gaussian prior on the deviation coefficients.

The prior is the IMRI_REL5_LM one (config.py, "prior arm"), built from the phase residual instead of the waveform:
    G        = J^T J of the phase residual at the injection, coefficients at mu (free parameters: m1, m2, a, p0, e0,
               Phi_phi0, Phi_r0 + the form's coefficients; central differences)
    mu       = the at-injection coefficients of results/phase_fit_{grid}_idx{p}_{form}.json
    Sigma_cc = coefficient block of G^-1, D = diag(Sigma_cc)^1/2, u1 = largest eigenvector of D^-1 Sigma_cc D^-1
    w_m2     = Sigma_cc^-1 Sigma_c,m2 (the coefficient combination m2 regresses on)
    F        = sum over dirs of v v^T / (k^2 v^T Sigma_cc v)   (width k "data" sigmas along each v)
The fit minimises |r|^2 + (c - mu)^T F (c - mu), seeded at the injection with c = mu (as the plain free fit).
Phases only, no noise weighting: a ranking, like phase_fit_v3.py.
    -> results/prior_fit_{grid}_idx{p}_{form}_{dirs}_k{k}.json
Run:  python prior_fit_v3.py --grid EMRI --point 4 --dirs u1,w_m2 --k 0.01
"""
import argparse
import json
import time

import numpy as np
from scipy.optimize import least_squares

import forms_v3 as V
from phase_fit_v3 import COEFF_STEP, MAX_NFEV, PHYS_FREE, STEP, Problem, summary

DIRS = ("u1", "w_m2")


# --- the prior ------------------------------------------------------------------------------------
def abs_steps(x0, n_phys):
    """Absolute central-difference steps: the relative STEP / COEFF_STEP times max(|x|, 1) (finite near zero)."""
    return np.array([STEP[n] * max(abs(v), 1.0) for n, v in zip(PHYS_FREE, x0[:n_phys])]
                    + [COEFF_STEP * max(abs(v), 1.0) for v in x0[n_phys:]])


def jacobian(res, x0, h):
    """d residual / dx by central differences, one column per parameter: (n_residual, n_x)."""
    cols = []
    for i in range(x0.size):
        e = np.zeros_like(x0)
        e[i] = h[i]
        cols.append((res(x0 + e) - res(x0 - e)) / (2 * h[i]))
    return np.array(cols).T


def covariance(G):
    """G^-1 in Jacobi-rescaled coordinates."""
    d = np.sqrt(np.abs(np.diag(G)))
    return np.linalg.inv(G / np.outer(d, d)) / np.outer(d, d)


def build_prior(G, n_phys, mu, k, dirs):
    """Rows L with L^T L = F, so that the prior adds |L (c - mu)|^2 to the cost."""
    S = covariance(G)
    ic = np.arange(n_phys, G.shape[0])                    # coefficient indices (x = [physical, coefficients])
    S_cc = S[np.ix_(ic, ic)]                              # coefficient covariance, physical parameters marginalised
    D = np.sqrt(np.diag(S_cc))                            # data sigma of each coefficient
    evals, evecs = np.linalg.eigh(S_cc / np.outer(D, D))  # correlation matrix; eigh sorts ascending
    # u1: largest correlation eigenvector (the flattest direction), back in raw coefficient units;
    # w_m2: the coefficient combination that m2 regresses on
    vecs = {"u1": evecs[:, -1] / D, "w_m2": np.linalg.solve(S_cc, S[ic, PHYS_FREE.index("m2")])}
    # one row per direction v: L_v = v / (k sqrt(v^T S_cc v)), so |L_v (c - mu)|^2 = (v.(c - mu))^2 / (k sigma_v)^2,
    # sigma_v = the data sigma of v.c; summed over rows, L^T L = F
    L = np.array([vecs[d] / (k * np.sqrt(float(vecs[d] @ S_cc @ vecs[d]))) for d in dirs])
    info = dict(mu=list(map(float, mu)), k=k, dirs=list(dirs), corr_evals=evals.tolist(), sigma_c=D.tolist(),
                u1=evecs[:, -1].tolist(), directions={d: vecs[d].tolist() for d in dirs})
    print(f"[prior] k = {k:g} along {', '.join(dirs)}; correlation eigenvalues {np.array2string(evals, precision=3)};"
          f" sigma_c {np.array2string(D, precision=3)}", flush=True)
    return L, info


# --- the fit --------------------------------------------------------------------------------------
def prior_fit(P, mu, k, dirs):
    n_phys = len(PHYS_FREE)
    x0 = np.array([P.inj[n] for n in PHYS_FREE] + list(mu))

    def split(x):
        return dict(P.inj, **dict(zip(PHYS_FREE, x[:n_phys]))), x[n_phys:]

    def data_res(x):
        return P.residual(*split(x))

    J = jacobian(data_res, x0, abs_steps(x0, n_phys))
    L, info = build_prior(J.T @ J, n_phys, mu, k, dirs)   # J^T J: the phase-residual analogue of the Fisher

    def res(x):
        # data rows + prior rows: least_squares then minimises |r|^2 + (c - mu)^T F (c - mu)
        return np.concatenate([data_res(x), L @ (x[n_phys:] - mu)])

    steps = np.array([STEP[n] for n in PHYS_FREE] + [COEFF_STEP] * len(mu))
    t0 = time.time()
    sol = least_squares(res, x0, method="trf", x_scale="jac", diff_step=steps,
                        max_nfev=MAX_NFEV * (x0.size + 1), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    theta, c = split(sol.x)
    r_data = sol.fun[:-len(dirs)]                         # the last len(dirs) entries are the prior rows
    return dict(prior=info, start=summary(data_res(x0)), final=summary(r_data),
                prior_term=float(np.sum(sol.fun[-len(dirs):] ** 2)), nfev=int(sol.nfev), status=sol.message,
                seconds=time.time() - t0, coeffs=list(map(float, c)), theta=theta,
                shift={n: float(theta[n] - P.inj[n]) for n in PHYS_FREE})


def run(grid, point, form_name, k, dirs):
    base = json.loads((V.RES / f"phase_fit_{grid}_idx{point}_{form_name}.json").read_text())
    mu = np.array(base["at_injection"]["coeffs"])         # prior centre: the at-injection coefficients
    P = Problem(grid, point, form_name, V.make_forms({}))
    out = dict(grid=grid, point=point, form=form_name, injection=P.inj, **prior_fit(P, mu, k, dirs))
    f = out["final"]
    print(f"[prior fit] rms dPhi_phi {f['rms_phi']:.4g}  rms dPhi_r {f['rms_r']:.4g}  prior term "
          f"{out['prior_term']:.3g}  nfev={out['nfev']}  {out['seconds']:.0f} s\n    coeffs: "
          + ", ".join(f"{v:+.6g}" for v in out["coeffs"]) + "\n    shift : "
          + ", ".join(f"{n}={v:+.4g}" for n, v in out["shift"].items()), flush=True)
    path = V.RES / f"prior_fit_{grid}_idx{point}_{form_name}_{'+'.join(dirs)}_k{k:g}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True, choices=("EMRI", "IMRI"))
    ap.add_argument("--point", required=True)
    ap.add_argument("--form", default="REL5_1")
    ap.add_argument("--k", type=float, required=True)
    ap.add_argument("--dirs", default="u1", help="comma list of " + ", ".join(DIRS))
    args = ap.parse_args()
    dirs = tuple(args.dirs.split(","))
    assert set(dirs) <= set(DIRS), dirs
    V.branch_check()
    run(args.grid, args.point, args.form, args.k, dirs)


if __name__ == "__main__":
    main()
