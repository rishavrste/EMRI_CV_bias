"""The free phase fit of phase_fit_v3.py, with a Gaussian prior on the deviation coefficients (CPU).

The prior is built the way the GPU fits build theirs (rel5_lm/prior.py), but from the phase residual r:

    G         J^T J of r at the injection, with the coefficients at mu (J by central differences)
    mu        the at_injection coefficients of results/phase_fit_{grid}_idx{p}_{form}.json
    Sigma_cc  the coefficient block of G^-1 (the physical parameters marginalised); D its diagonal sigmas
    u1        the largest eigenvector of the correlation matrix D^-1 Sigma_cc D^-1 (the flattest coefficient
              direction), back in raw coefficient units
    w_m2      Sigma_cc^-1 Sigma_c,m2: the coefficient combination that m2 regresses on

Each chosen direction v gets a width of k data sigmas along v, as one extra residual row

    v . (c - mu) / (k sigma_v),      sigma_v = sqrt(v^T Sigma_cc v)

so least_squares minimises  |r|^2 + (c - mu)^T F (c - mu),  starting at the injection with c = mu.

-> results/prior_fit_{grid}_idx{p}_{form}_{dirs}_k{k}.json
Run:  python prior_fit_v3.py --grid EMRI --point 4 --dirs u1,w_m2 --k 0.01

--sigma S instead of --k (2026-11-26): an independent Gaussian N(0, S^2) on EVERY coefficient, centred at 0 (the GR /
0PA value), S in coefficient units; one residual row c_j / S per coefficient, no J^T J needed. The fit starts as the
free fit does (injection, coefficients at the at_injection values), so a tight S pulls it back towards 0PA.
-> results/prior_fit_{grid}_idx{p}_{form}_zero_s{S}.json
Run:  python prior_fit_v3.py --grid IMRI --point 4 --form REL4_1 --sigma 10
"""
import argparse
import json
import time

import numpy as np
from scipy.optimize import least_squares

import forms_v3 as V
from phase_fit_v3 import COEFF_STEP, MAX_NFEV, PHYS_FREE, STEP, Problem, summary

DIRS = ("u1", "w_m2")


def covariance(G):
    """G^-1, inverted after scaling G to a unit diagonal (G spans many orders of magnitude)."""
    d = np.sqrt(np.abs(np.diag(G)))
    return np.linalg.inv(G / np.outer(d, d)) / np.outer(d, d)


def build_prior(G, n_phys, mu, k, dirs):
    """The prior rows L, one per direction, so that the prior adds |L (c - mu)|^2 to the cost.
    G is ordered [physical parameters (n_phys)..., coefficients...]."""
    S = covariance(G)
    ic = np.arange(n_phys, G.shape[0])                       # the coefficient positions
    S_cc = S[np.ix_(ic, ic)]
    D = np.sqrt(np.diag(S_cc))                               # data sigma of each coefficient
    evals, evecs = np.linalg.eigh(S_cc / np.outer(D, D))     # correlation matrix; eigh sorts ascending
    vecs = {"u1": evecs[:, -1] / D,                          # flattest direction, back in raw units
            "w_m2": np.linalg.solve(S_cc, S[ic, PHYS_FREE.index("m2")])}
    # row v / (k sigma_v): its square is (v.(c - mu))^2 / (k sigma_v)^2
    L = np.array([vecs[d] / (k * np.sqrt(float(vecs[d] @ S_cc @ vecs[d]))) for d in dirs])
    info = dict(mu=list(map(float, mu)), k=k, dirs=list(dirs), corr_evals=evals.tolist(), sigma_c=D.tolist(),
                u1=evecs[:, -1].tolist(), directions={d: vecs[d].tolist() for d in dirs})
    print(f"[prior] k = {k:g} along {', '.join(dirs)}; correlation eigenvalues {np.array2string(evals, precision=3)};"
          f" sigma_c {np.array2string(D, precision=3)}", flush=True)
    return L, info


def prior_fit(P, mu, k, dirs):
    """The free fit (all PHYS_FREE and the coefficients) with the prior rows appended to the residual."""
    n_phys = len(PHYS_FREE)
    x0 = np.array([P.inj[n] for n in PHYS_FREE] + list(mu))   # start: injection, coefficients at mu

    def split(x):
        """x -> (full theta dict, coefficients)."""
        return dict(P.inj, **dict(zip(PHYS_FREE, x[:n_phys]))), x[n_phys:]

    def data_res(x):
        return P.residual(*split(x))

    # 1. The data Fisher G = J^T J at x0. Central differences, absolute step = relative step * max(|x|, 1).
    h = np.array([STEP[n] * max(abs(v), 1.0) for n, v in zip(PHYS_FREE, x0[:n_phys])]
                 + [COEFF_STEP * max(abs(v), 1.0) for v in x0[n_phys:]])
    J = np.empty((P.sig.size, x0.size))
    for i in range(x0.size):
        e = np.zeros_like(x0)
        e[i] = h[i]
        J[:, i] = (data_res(x0 + e) - data_res(x0 - e)) / (2 * h[i])
    L, info = build_prior(J.T @ J, n_phys, mu, k, dirs)

    # 2. The fit: data residual followed by the prior rows
    def res(x):
        return np.concatenate([data_res(x), L @ (x[n_phys:] - mu)])

    steps = np.array([STEP[n] for n in PHYS_FREE] + [COEFF_STEP] * len(mu))
    t0 = time.time()
    sol = least_squares(res, x0, method="trf", x_scale="jac", diff_step=steps,
                        max_nfev=MAX_NFEV * (x0.size + 1), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    theta, c = split(sol.x)
    r_data, r_prior = sol.fun[:-len(dirs)], sol.fun[-len(dirs):]      # the last rows are the prior's
    return dict(prior=info, start=summary(data_res(x0)), final=summary(r_data),
                prior_term=float(np.sum(r_prior ** 2)), nfev=int(sol.nfev), status=sol.message,
                seconds=time.time() - t0, coeffs=list(map(float, c)), theta=theta,
                shift={n: float(theta[n] - P.inj[n]) for n in PHYS_FREE})


def zero_prior_fit(P, c_start, sigma):
    """The free fit with N(0, sigma^2) on each coefficient: rows c_j / sigma appended to the phase residual."""
    n_phys = len(PHYS_FREE)
    x0 = np.array([P.inj[n] for n in PHYS_FREE] + list(c_start))   # start: injection, at_injection coefficients

    def split(x):
        return dict(P.inj, **dict(zip(PHYS_FREE, x[:n_phys]))), x[n_phys:]

    def res(x):
        return np.concatenate([P.residual(*split(x)), x[n_phys:] / sigma])

    steps = np.array([STEP[n] for n in PHYS_FREE] + [COEFF_STEP] * len(c_start))
    t0 = time.time()
    sol = least_squares(res, x0, method="trf", x_scale="jac", diff_step=steps,
                        max_nfev=MAX_NFEV * (x0.size + 1), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    theta, c = split(sol.x)
    n_c = len(c_start)
    r_data, r_prior = sol.fun[:-n_c], sol.fun[-n_c:]
    return dict(prior=dict(centre=0.0, sigma=sigma, kind="N(0, sigma^2) on each coefficient"),
                start=summary(P.residual(*split(x0))), final=summary(r_data),
                prior_term=float(np.sum(r_prior ** 2)), nfev=int(sol.nfev), status=sol.message,
                seconds=time.time() - t0, coeffs=list(map(float, c)), theta=theta,
                shift={n: float(theta[n] - P.inj[n]) for n in PHYS_FREE})


def run_zero(grid, point, form_name, sigma):
    base = json.loads((V.RES / f"phase_fit_{grid}_idx{point}_{form_name}.json").read_text())
    c_start = np.array(base["at_injection"]["coeffs"])
    P = Problem(grid, point, form_name, V.make_forms())
    out = dict(grid=grid, point=point, form=form_name, injection=P.inj, **zero_prior_fit(P, c_start, sigma))
    f = out["final"]
    print(f"[zero prior, sigma {sigma:g}] rms dPhi_phi {f['rms_phi']:.4g}  rms dPhi_r {f['rms_r']:.4g}  prior term "
          f"{out['prior_term']:.3g}  nfev={out['nfev']}  {out['seconds']:.0f} s\n    coeffs: "
          + ", ".join(f"{v:+.6g}" for v in out["coeffs"]) + "\n    shift : "
          + ", ".join(f"{n}={v:+.4g}" for n, v in out["shift"].items()), flush=True)
    path = V.RES / f"prior_fit_{grid}_idx{point}_{form_name}_zero_s{sigma:g}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}", flush=True)


def run(grid, point, form_name, k, dirs):
    base = json.loads((V.RES / f"phase_fit_{grid}_idx{point}_{form_name}.json").read_text())
    mu = np.array(base["at_injection"]["coeffs"])
    P = Problem(grid, point, form_name, V.make_forms())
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
    ap.add_argument("--k", type=float, default=None, help="width in data sigmas along --dirs (prior centred at the at_injection coefficients)")
    ap.add_argument("--sigma", type=float, default=None, help="instead of --k: N(0, sigma^2) on every coefficient")
    ap.add_argument("--dirs", default="u1", help="comma list of " + ", ".join(DIRS))
    args = ap.parse_args()
    assert (args.k is None) != (args.sigma is None), "give exactly one of --k, --sigma"
    V.branch_check()
    if args.sigma is not None:
        run_zero(args.grid, args.point, args.form, args.sigma)
        return
    dirs = tuple(args.dirs.split(","))
    assert set(dirs) <= set(DIRS), dirs
    run(args.grid, args.point, args.form, args.k, dirs)


if __name__ == "__main__":
    main()
