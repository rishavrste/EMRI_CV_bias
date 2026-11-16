"""Gaussian prior on the five REL5_1 coefficients, for lm.lm_climb(prior=...).

The LM objective with a prior is  Q = chi2 + (theta - mu)^T F (theta - mu),  F non-zero on the coefficients only.
F is built once, from the data Fisher G at the start of an arm, and held fixed:

    Sigma    = G^-1 (Jacobi-rescaled inverse), Sigma_cc its coefficient block (physical parameters marginalised)
    D        = diag(Sigma_cc)^1/2,  R = D^-1 Sigma_cc D^-1 (correlation), (lam_max, u) its largest eigenpair
    directions a prior can constrain, as raw-coefficient vectors v (the constrained quantity is v^T (c - mu)):
        "u1"   = u / D                          the flattest coefficient direction
        "w_m2" = Sigma_cc^-1 Sigma_c,m2         the combination m2 regresses on
    per direction  F_cc += v v^T / (k^2 v^T Sigma_cc v)      (width k data sigmas along v)
    "all5"         F_cc += Sigma_cc^-1 / k^2                  (width k data sigmas in every direction)

mu is the start theta with its coefficients replaced by the centre mu_c (F does not touch the physical block).
The arm settings (k, directions, centre, start) are the grid config's PRIOR_* dicts.
"""
import numpy as np

import config as C
from .lm import fisher_and_gradient


# --- Fisher algebra ---------------------------------------------------------------
def covariance(G):
    """G^-1, inverted in Jacobi-rescaled coordinates."""
    d = np.sqrt(np.abs(np.diag(G)))
    return np.linalg.inv(G / np.outer(d, d)) / np.outer(d, d)


def coeff_index(names):
    """Positions of c_p, c_e, c_Omphi, c_Omr, K in the parameter vector."""
    return [names.index(n) for n in C.DEV_SLOTS]


def flattest_direction(S_cc):
    """D, the correlation eigenvalues and the largest eigenvector u of the coefficient block."""
    D = np.sqrt(np.diag(S_cc))                                # data sigma of each coefficient
    evals, evecs = np.linalg.eigh(S_cc / np.outer(D, D))      # correlation matrix; eigh sorts ascending
    return D, evals, evecs[:, -1]                             # largest eigenvalue = least constrained combination


def directions(S, names, u, D):
    """The rank-1 directions, as raw-coefficient vectors v."""
    ic = coeff_index(names)
    S_cc = S[np.ix_(ic, ic)]
    # u1: u back in raw coefficient units; w_m2: regression of m2 on the coefficients, so v.c is the combination
    # whose movement drags m2 along
    return {"u1": u / D, "w_m2": np.linalg.solve(S_cc, S[ic, names.index("m2")])}


def coefficient_prior(S_cc, V, dirs, width):
    """F_cc (5 x 5) for the direction set dirs at width k."""
    F_cc = np.zeros_like(S_cc)
    for d in dirs:
        if d == "all5":
            # the data's own coefficient information, scaled up by 1/k^2: in every direction the prior sigma is
            # k times the data sigma (k = 0.1 -> prior 100x more informative than the data)
            F_cc += np.linalg.inv(S_cc) / width ** 2
        else:
            # rank one: only the combination v.c is constrained, to k times its data sigma sqrt(v^T S_cc v)
            v = V[d]
            F_cc += np.outer(v, v) / (width ** 2 * float(v @ S_cc @ v))
    return F_cc


def prior_from_fisher(G, names, theta, width, dirs, mu_c=None):
    """The prior dict (F n x n, mu n) and its diagnostics, from the data Fisher G at theta."""
    ic = coeff_index(names)
    S = covariance(G)                         # full covariance (14 x 14)
    S_cc = S[np.ix_(ic, ic)]                  # its coefficient block = coefficient covariance, physical marginalised
    D, evals, u = flattest_direction(S_cc)
    V = directions(S, names, u, D)
    F = np.zeros_like(G)                      # n x n, zero outside the coefficient block
    F[np.ix_(ic, ic)] = coefficient_prior(S_cc, V, dirs, width)
    mu = np.array(theta, dtype=float)         # physical entries of mu do not matter (F is zero there)
    if mu_c is not None:
        mu[ic] = mu_c                         # the prior centre of the coefficients
    return dict(F=F, mu=mu, u=u, lam_max=float(evals[-1]), width=width, dirs=list(dirs),
                directions={d: V[d].tolist() for d in dirs if d in V}, corr_evals=evals, sigma_c=D, G_start=G)


# --- at a grid point ----------------------------------------------------------------
def build_prior(P, theta, width, dirs, mu_c=None, free_coeffs=None):
    """The prior at theta (model.build_point dict P): data Fisher from SEF at theta, then prior_from_fisher.
    free_coeffs: the earlier unconstrained fit's coefficients, for the drift diagnostic (optional)."""
    dH, _ = P["derivs"](theta, None)                          # SEF derivatives at the start (fresh step search)
    G, _ = fisher_and_gradient(P, dH, P["residual"](P["make_h"](theta)))   # data Fisher; the gradient is unused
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
    """How far the unconstrained fit's coefficients sit from the prior centre, in correlation units: the share of
    |D^-1 dc|^2 along u and the offset along u in data sigmas. None without a free fit."""
    if free_coeffs is None:
        return None
    dc = (np.asarray(free_coeffs) - np.asarray(mu_c)) / D
    along = float(dc @ u)
    out = dict(frac_along_u=along ** 2 / float(dc @ dc), sigmas_along_u=along / np.sqrt(lam),
               norm_corr_units=float(np.linalg.norm(dc)))
    print(f"[prior] the free fit sits {out['sigmas_along_u']:+.2f} sigma along u from the centre; "
          f"{100 * out['frac_along_u']:.1f}% of the offset (correlation units) lies along u", flush=True)
    return out


# --- JSON ------------------------------------------------------------------------------
def to_record(prior):
    """JSON-safe copy of the prior dict (arrays -> lists), stored as "prior" in each lm_*.json."""
    return {k: np.asarray(v).tolist() if isinstance(v, np.ndarray) else v for k, v in prior.items()}


def from_record(rec):
    """The (F, mu) the climb needs, back from a stored record: later rungs of an arm reuse the same F."""
    return dict(F=np.array(rec["F"]), mu=np.array(rec["mu"]))
