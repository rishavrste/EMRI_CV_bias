"""Gaussian prior on the deviation coefficients (config.DEV_SLOTS), for lm.lm_climb(prior=...).

With a prior the LM minimises

    Q = chi2 + (theta - mu)^T F (theta - mu)

F is zero outside the coefficient block. It is built once, from the data Fisher G at the start of an arm, and then
held fixed for every step and every rung of that arm.

How F is built
--------------
    Sigma     = G^-1 (rescaled inverse); Sigma_cc = its coefficient block, i.e. the coefficient covariance with the
                physical parameters marginalised
    D         = sqrt(diag Sigma_cc), the data sigma of each coefficient
    R         = D^-1 Sigma_cc D^-1, the correlation matrix, with eigenpairs (lam_j, u_j); lam_1 the largest

The directions a prior can constrain, each as a raw-coefficient vector v (the constrained quantity is v.(c - mu)):

    "u1", "u2", ...      v = u_j / D                   the j-th flattest coefficient direction (u1 the flattest)
    "w_m2", "w_a", ...   v = Sigma_cc^-1 Sigma_c,X     the coefficient combination the physical parameter X
                                                       regresses on (moving it drags X along)

and the F_cc each adds, for a width of k data sigmas:

    one direction v      F_cc += v v^T / (k^2 v^T Sigma_cc v)    k data sigmas along v only
    "all" ("all5")       F_cc += Sigma_cc^-1 / k^2               k data sigmas in every direction

mu is the start theta with its coefficients replaced by the centre mu_c. Its physical entries do not matter, since F
is zero there. The arm settings (k, directions, centre, start) are the grid config's PRIOR_* dicts.
"""
import numpy as np

import config as C
from .lm import fisher_and_gradient

ALL = ("all", "all5")                     # the every-direction prior ("all5" is its REL5_1 name)


def covariance(G):
    """G^-1, inverted after scaling G to a unit diagonal (G spans many orders of magnitude)."""
    d = np.sqrt(np.abs(np.diag(G)))
    return np.linalg.inv(G / np.outer(d, d)) / np.outer(d, d)


def coeff_index(names):
    """Positions of the deviation coefficients (config.DEV_SLOTS) in the parameter vector."""
    return [names.index(n) for n in C.DEV_SLOTS]


def correlation_modes(S_cc):
    """D, and the eigenvalues and eigenvectors (columns) of the coefficient correlation matrix, ascending.
    The last one (largest eigenvalue) is the least constrained combination."""
    D = np.sqrt(np.diag(S_cc))
    evals, evecs = np.linalg.eigh(S_cc / np.outer(D, D))
    return D, evals, evecs


def prior_from_fisher(G, names, theta, width, dirs, mu_c=None):
    """The prior dict (F n x n, mu n, and diagnostics) from the data Fisher G at theta.
    width = k, dirs = the directions (see the module docstring), mu_c = the centre of the coefficients."""
    ic = coeff_index(names)
    S = covariance(G)                         # full covariance
    S_cc = S[np.ix_(ic, ic)]                  # coefficient block = coefficient covariance, physical marginalised
    D, evals, evecs = correlation_modes(S_cc)

    # The rank-1 directions as raw-coefficient vectors v
    V = {}
    for d in dirs:
        if d in ALL:
            continue
        if d.startswith("u"):                 # "u{j}": j-th flattest mode, back in raw coefficient units
            V[d] = evecs[:, -int(d[1:])] / D
        else:                                 # "w_{X}": regression of the physical parameter X on the coefficients
            V[d] = np.linalg.solve(S_cc, S[ic, names.index(d[2:])])

    # The coefficient block of F
    F_cc = np.zeros_like(S_cc)
    for d in dirs:
        if d in ALL:
            # the data's own coefficient information scaled by 1/k^2: in every direction the prior sigma is k times
            # the data sigma (k = 0.1 -> the prior is 100x more informative than the data)
            F_cc += np.linalg.inv(S_cc) / width ** 2
        else:
            # rank one: only v.c is constrained, to k times its data sigma sqrt(v^T Sigma_cc v)
            v = V[d]
            F_cc += np.outer(v, v) / (width ** 2 * float(v @ S_cc @ v))
    F = np.zeros_like(G)
    F[np.ix_(ic, ic)] = F_cc

    mu = np.array(theta, dtype=float)
    if mu_c is not None:
        mu[ic] = mu_c                         # the prior centre of the coefficients
    return dict(F=F, mu=mu, u=evecs[:, -1], lam_max=float(evals[-1]), width=width, dirs=list(dirs),
                directions={d: V[d].tolist() for d in dirs if d in V}, corr_evals=evals, sigma_c=D, G_start=G)


def build_prior(P, theta, width, dirs, mu_c=None, free_coeffs=None):
    """The prior at theta (P is the model.build_point dict): the data Fisher from SEF at theta, then
    prior_from_fisher. free_coeffs: the unconstrained fit's coefficients, only for the drift diagnostic."""
    dH, _ = P["derivs"](theta, None)                          # SEF derivatives at the start (fresh step search)
    G, _ = fisher_and_gradient(P, dH, P["residual"](P["make_h"](theta)))   # the gradient is not needed
    prior = prior_from_fisher(G, P["names"], theta, width, dirs, mu_c)
    ic = coeff_index(P["names"])
    print(f"[prior] width k = {width:g} data sigma along {', '.join(dirs)}; correlation eigenvalues "
          f"{np.array2string(prior['corr_evals'], precision=3)}; u = "
          + ", ".join(f"{n} {x:+.3f}" for n, x in zip(C.DEV_SLOTS, prior["u"]))
          + "; sigma_c = " + ", ".join(f"{n} {x:.3g}" for n, x in zip(C.DEV_SLOTS, prior["sigma_c"])), flush=True)
    print("[prior] centre " + ", ".join(f"{n} {x:+.4g}" for n, x in zip(C.DEV_SLOTS, prior["mu"][ic])), flush=True)
    prior["drift_check"] = drift(free_coeffs, prior["mu"][ic], prior["u"], prior["lam_max"], prior["sigma_c"])
    return prior


def drift(free_coeffs, mu_c, u, lam, D):
    """Where the unconstrained fit's coefficients sit relative to the prior centre, in correlation units:
    the share of |D^-1 dc|^2 along u, and the offset along u in data sigmas. None without a free fit."""
    if free_coeffs is None:
        return None
    dc = (np.asarray(free_coeffs) - np.asarray(mu_c)) / D
    along = float(dc @ u)
    out = dict(frac_along_u=along ** 2 / float(dc @ dc), sigmas_along_u=along / np.sqrt(lam),
               norm_corr_units=float(np.linalg.norm(dc)))
    print(f"[prior] the free fit sits {out['sigmas_along_u']:+.2f} sigma along u from the centre; "
          f"{100 * out['frac_along_u']:.1f}% of the offset (correlation units) lies along u", flush=True)
    return out


def to_record(prior):
    """JSON-safe copy of the prior dict (arrays -> lists), stored as "prior" in each lm_*.json."""
    return {k: np.asarray(v).tolist() if isinstance(v, np.ndarray) else v for k, v in prior.items()}


def from_record(rec):
    """The (F, mu) the climb needs, back from a stored record: the later rungs of an arm reuse the same F."""
    return dict(F=np.array(rec["F"]), mu=np.array(rec["mu"]))
