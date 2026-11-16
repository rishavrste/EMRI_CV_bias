"""Damped Levenberg-Marquardt (iterated Cutler-Vallisneri) climb.

chi2 = <s-h|s-h>; Gauss-Newton Hessian G_ij = <d_i h|d_j h>, gradient g_i = <d_i h|s-h>;
the damped step solves (G + lam diag G) delta = g, with Nielsen gain-ratio updates of lam.

With C.REGULARISE the damped matrix A = G + lam diag G is inverted explicitly and regularised,
    eps = ||A A^-1 - 1||_F,    Sigma_reg = A^-1 + eps diag(A^-1),    delta = Sigma_reg g,
so the added diagonal baseline grows with the inversion error.

Optional Gaussian prior (prior = dict(F=..., mu=...), n x n prior Fisher F and mean mu):
    objective  Q = chi2 + (theta - mu)^T F (theta - mu)
    G -> G + F,    g -> g - F (theta - mu)
so the step solves (G + F + lam diag(G + F)) delta = g - F (theta - mu), and the gain ratio and rel_tol use Q.
prior = None is the plain climb, unchanged. The prior itself is built in prior.py.
"""
import numpy as np

import config as C


def project_physical(names, vec):
    """Clip each parameter into its physical box [C.PHYS_LO, C.PHYS_HI] (e.g. |a| <= 0.999, 0 <= e0 <= 0.99);
    parameters not listed there are unbounded."""
    out = np.array(vec, dtype=float)
    for i, nm in enumerate(names):
        out[i] = min(max(out[i], C.PHYS_LO.get(nm, -np.inf)), C.PHYS_HI.get(nm, np.inf))
    return out


def sigma_from_fisher(G):
    """1-sigma widths, inverting G in Jacobi-rescaled coordinates."""
    # G spans many orders of magnitude (masses vs coefficients): invert D^-1 G D^-1 (unit diagonal), then undo D
    d = np.sqrt(np.abs(np.diag(G)))
    if np.any(d <= 0):
        return np.full(len(G), np.nan)
    try:
        C_hat = np.linalg.inv(G / np.outer(d, d))
    except np.linalg.LinAlgError:
        return np.full(len(G), np.nan)
    return np.sqrt(np.abs(np.diag(C_hat))) / d


def fisher_and_gradient(P, dH, r):
    """G_ij = <d_i h|d_j h> and g_i = <d_i h|r>, r = s - h; dH from model.derivs. chi2 is then locally
    chi2(theta + delta) ~ chi2 - 2 delta.g + delta.G.delta, minimised by G delta = g (Gauss-Newton / CV step)."""
    inner, n = P["inner"], len(dH)
    G = np.array([[inner(dH[i], dH[j]) for j in range(n)] for i in range(n)])
    g = np.array([inner(dH[j], r) for j in range(n)])
    return G, g


def plain_delta(A, g):
    """Damped step from a linear solve; no regularisation (eps = 0)."""
    return np.linalg.solve(A, g), 0.0


def regularised_delta(A, g):
    """Damped step through the regularised inverse Sigma_reg = A^-1 + eps diag(A^-1)."""
    A_inv = np.linalg.inv(A)
    eps = float(np.linalg.norm(A @ A_inv - np.eye(len(A)), "fro"))
    sigma_reg = A_inv + eps * np.diag(np.diag(A_inv))
    return sigma_reg @ g, eps


def prior_penalty(prior, vec):
    """(theta - mu)^T F (theta - mu); 0 without a prior."""
    if prior is None:
        return 0.0
    dv = np.asarray(vec, dtype=float) - prior["mu"]
    return float(dv @ prior["F"] @ dv)


def with_prior(prior, cur, G, g):
    """Posterior Gauss-Newton Hessian and gradient: G + F, g - F (theta - mu)."""
    if prior is None:
        return G, g
    # Q = chi2 + (theta - mu)^T F (theta - mu): its Hessian adds F, its (half, negative) gradient adds -F (theta - mu)
    return G + prior["F"], g - prior["F"] @ (np.asarray(cur, dtype=float) - prior["mu"])


def lm_step(P, cur, G, g, c0, lam, objective=None):
    """One damped step: shrink lam on a gain (Nielsen), raise it on a loss; None if none helps.
    objective (default P["chi2r"]) scores a candidate; G, g and c0 must belong to the same objective.
    Also returns the eps of the accepted (or last tried) regularised inverse."""
    objective = P["chi2r"] if objective is None else objective
    dvec = np.abs(np.diag(G)) + 1e-30      # Marquardt scaling: damp each parameter by its own diagonal
    step_delta = regularised_delta if C.REGULARISE else plain_delta
    eps = float("nan")
    for attempt in range(2):
        if attempt == 1:
            lam = C.LAMBDA0                 # one restart from a sane damping before giving up
        for _ in range(C.MAX_INNER):        # try steps with growing lam until one lowers the objective
            try:
                delta, eps = step_delta(G + lam * np.diag(dvec), g)    # (G + lam diag G) delta = g
            except np.linalg.LinAlgError:
                lam = min(lam * C.LAMBDA_UP, C.LAMBDA_MAX)
                continue
            # decrease predicted by the quadratic model, 2 delta.g - delta.G.delta
            pred = (float(2.0 * delta @ g - delta @ G @ delta) if C.REGULARISE   # model decrease
                    else float(delta @ (g + lam * dvec * delta)))          # = same, exact solve
            cand = project_physical(P["names"], cur + delta)
            c1 = objective(cand)                                       # true objective at the candidate (one waveform)
            gain = (c0 - c1) / pred if pred > 0 else -1.0              # actual / predicted decrease
            if gain > 0.0:
                # accepted. Nielsen factor max(1/3, 1 - (2 gain - 1)^3): gain 1 (model exact) -> lam / 3,
                # gain 0.5 -> unchanged, gain -> 0 (barely downhill) -> lam x 2
                lam = max(lam * max(1.0 / 3.0, 1.0 - (2.0 * gain - 1.0) ** 3), C.LAMBDA_MIN)
                return cand, c1, lam, eps
            lam = min(lam * C.LAMBDA_UP, C.LAMBDA_MAX)                 # rejected: damp harder (shorter, gradient-like)
    return None, c0, lam, eps


def lm_climb(P, theta0, tag, on_iter=None, max_iters=None, rel_tol=None, prior=None):
    """Iterate lm_step from theta0; on_iter(cur, sigma, history) is called after every iteration
    so the caller can checkpoint. max_iters, rel_tol default to C.LM_MAX_ITERS, C.REL_TOL.
    prior: optional dict(F, mu), see the module docstring; sigma is then the posterior one (G + F).
    Returns final theta, sigma, info and the per-iteration history."""
    max_iters = C.LM_MAX_ITERS if max_iters is None else max_iters
    rel_tol = C.REL_TOL if rel_tol is None else rel_tol
    inner, s = P["inner"], P["s"]
    cur = project_physical(P["names"], theta0)
    lam, deltas, sigma = C.LAMBDA0, None, np.full(len(P["names"]), np.nan)
    history, n_accept, stop = [], 0, "max_iters"

    def objective(vec):
        return P["chi2r"](vec) + prior_penalty(prior, vec)

    for it in range(max_iters):
        if it % C.RECOMPUTE_DELTAS_EVERY == 0:
            deltas = None                   # re-scan SEF's stable steps
        # 1. derivatives, template and residual at the current point
        dH, found = P["derivs"](cur, deltas)
        deltas = found if deltas is None else deltas
        h = P["make_h"](cur)
        r = P["residual"](h)
        # 2. Gauss-Newton system (with the prior added if any) and the current objective
        G, g = fisher_and_gradient(P, dH, r)
        G, g = with_prior(prior, cur, G, g)
        sigma = sigma_from_fisher(G)                # current 1-sigma widths (posterior ones with a prior)
        c0 = inner(r, r) + prior_penalty(prior, cur)
        ovc = inner(s, h) / np.sqrt(inner(s, s) * inner(h, h))
        rec = dict(it=it, theta=[float(v) for v in cur], overlap=float(ovc), chi2=float(c0),
                   lam=float(lam))
        if prior is not None:
            rec["prior_term"] = prior_penalty(prior, cur)      # chi2 above is then chi2 + prior_term
        if ovc > C.OVERLAP_TARGET:
            history.append(rec)
            stop = "overlap_target"
            break

        # 3. one damped step; stop when no lam helps or the relative decrease is below rel_tol
        nxt, c1, lam, eps = lm_step(P, cur, G, g, c0, lam, objective)
        rel = (c0 - c1) / c0 if nxt is not None else 0.0
        rec.update(rel=float(rel), lam_after=float(lam), accepted=nxt is not None, eps=eps)
        history.append(rec)
        print(f"    LM {tag} it {it:>3} lam={lam:.1e} ov={ovc:.12f} chi2={c0:.6e} rel={rel:.1e}"
              + (f" prior={rec['prior_term']:.3e}" if prior is not None else "")
              + (f" eps={eps:.2e}" if C.REGULARISE else ""), flush=True)
        if nxt is None:
            stop = "lambda_exhausted"
            break
        cur, n_accept = nxt, n_accept + 1
        if on_iter is not None:
            on_iter(cur, sigma, history)
        if rel < rel_tol:
            stop = "rel_tol"
            break

    info = dict(n_iter=len(history), n_accept=n_accept, lam_final=float(lam), stop_reason=stop)
    return cur, sigma, info, history
