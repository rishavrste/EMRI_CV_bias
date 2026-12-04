"""Damped Levenberg-Marquardt climb (iterated Cutler-Vallisneri step) on chi2 = <s - h | s - h>.

The step
--------
Near the current point theta, the template is linear in the step delta, h(theta + delta) ~ h + delta_i d_i h, so

    chi2(theta + delta)  ~  chi2 - 2 delta.g + delta.G.delta
    G_ij = <d_i h | d_j h>      (Gauss-Newton Hessian = the Fisher matrix)
    g_i  = <d_i h | s - h>      (half the downhill gradient)

The undamped minimum is G delta = g (the Cutler-Vallisneri step). LM damps it:

    (G + lam diag G) delta = g

Small lam gives the full CV step; large lam gives a short step along the gradient, each parameter scaled by its own
diagonal. After each trial the gain ratio  (actual decrease) / (decrease predicted by the quadratic)  decides:
accept and lower lam (Nielsen's rule), or reject and raise lam by LAMBDA_UP.

Optional regularised inverse (config.REGULARISE)
------------------------------------------------
The damped matrix A = G + lam diag G is inverted explicitly, and the inverse is padded by its own error:

    eps = ||A A^-1 - 1||_F,    Sigma_reg = A^-1 + eps diag(A^-1),    delta = Sigma_reg g

Optional Gaussian prior (prior = dict(F=..., mu=...), built in prior.py)
------------------------------------------------------------------------
The objective becomes  Q = chi2 + (theta - mu)^T F (theta - mu).  Its Gauss-Newton system is

    G -> G + F,    g -> g - F (theta - mu)

and the gain ratio and the rel_tol stop use Q in place of chi2. prior = None is the plain climb.
"""
import numpy as np

import config as C


def project_physical(names, vec):
    """Clip each parameter into its physical box [C.PHYS_LO, C.PHYS_HI] (e.g. |a| <= 0.999, 0 <= e0 <= 0.99).
    Parameters not listed there are unbounded."""
    out = np.array(vec, dtype=float)
    for i, nm in enumerate(names):
        out[i] = min(max(out[i], C.PHYS_LO.get(nm, -np.inf)), C.PHYS_HI.get(nm, np.inf))
    return out


def sigma_from_fisher(G):
    """1-sigma widths sqrt(diag G^-1). NaN if G cannot be inverted.

    G spans many orders of magnitude (masses next to coefficients), so it is inverted in rescaled coordinates:
    with D = sqrt(diag G), invert D^-1 G D^-1 (unit diagonal), then undo D."""
    d = np.sqrt(np.abs(np.diag(G)))
    if np.any(d <= 0):
        return np.full(len(G), np.nan)
    try:
        C_hat = np.linalg.inv(G / np.outer(d, d))
    except np.linalg.LinAlgError:
        return np.full(len(G), np.nan)
    return np.sqrt(np.abs(np.diag(C_hat))) / d


def fisher_and_gradient(P, dH, r):
    """G_ij = <d_i h | d_j h> and g_i = <d_i h | r>, with r = s - h and dH the derivatives from model.derivs."""
    inner, n = P["inner"], len(dH)
    G = np.array([[inner(dH[i], dH[j]) for j in range(n)] for i in range(n)])
    g = np.array([inner(dH[j], r) for j in range(n)])
    return G, g


def lm_step(P, cur, G, g, c0, lam, objective=None):
    """One accepted damped step from cur, or None if no lam lowers the objective.

    G, g    the Gauss-Newton system at cur (with the prior already added, if any)
    c0      the objective at cur
    objective(vec) scores a candidate; default P["chi2r"]. It must be the objective that G, g and c0 belong to.

    lam is raised by LAMBDA_UP after every rejected trial, up to MAX_INNER trials. If all of them fail, lam is
    reset to LAMBDA0 and the MAX_INNER trials are tried once more before giving up.
    Returns (candidate or None, its objective, the new lam, eps of the last inverse; NaN without REGULARISE)."""
    objective = P["chi2r"] if objective is None else objective
    dvec = np.abs(np.diag(G)) + 1e-30          # Marquardt scaling: damp each parameter by its own diagonal
    eps = float("nan")
    for attempt in range(2):
        if attempt == 1:
            lam = C.LAMBDA0                     # the one restart, from a sane damping
        for _ in range(C.MAX_INNER):
            A = G + lam * np.diag(dvec)         # the damped matrix
            try:
                if C.REGULARISE:
                    A_inv = np.linalg.inv(A)
                    eps = float(np.linalg.norm(A @ A_inv - np.eye(len(A)), "fro"))
                    delta = (A_inv + eps * np.diag(np.diag(A_inv))) @ g
                else:
                    delta, eps = np.linalg.solve(A, g), 0.0
            except np.linalg.LinAlgError:
                lam = min(lam * C.LAMBDA_UP, C.LAMBDA_MAX)
                continue

            # The decrease the quadratic model predicts, 2 delta.g - delta.G.delta. With an exact solve of
            # A delta = g this equals delta.(g + lam dvec delta), the form used then.
            if C.REGULARISE:
                predicted = float(2.0 * delta @ g - delta @ G @ delta)
            else:
                predicted = float(delta @ (g + lam * dvec * delta))

            cand = project_physical(P["names"], cur + delta)
            c1 = objective(cand)                # the true objective at the candidate: one waveform
            gain = (c0 - c1) / predicted if predicted > 0 else -1.0
            if gain > 0.0:
                # Accept. Nielsen: lam *= max(1/3, 1 - (2 gain - 1)^3), so
                #   gain 1 (the model was exact) -> lam / 3;  gain 0.5 -> unchanged;  gain -> 0 (barely downhill) -> 2 lam
                lam = max(lam * max(1.0 / 3.0, 1.0 - (2.0 * gain - 1.0) ** 3), C.LAMBDA_MIN)
                return cand, c1, lam, eps
            lam = min(lam * C.LAMBDA_UP, C.LAMBDA_MAX)    # reject: damp harder (shorter, more gradient-like step)
    return None, c0, lam, eps


def lm_climb(P, theta0, tag, on_iter=None, max_iters=None, rel_tol=None, prior=None):
    """The LM climb from theta0.

    P         model.build_point dict (names, s, make_h, residual, chi2r, derivs, inner)
    on_iter   on_iter(cur, sigma, history), called after every accepted step, so the caller can checkpoint
    max_iters, rel_tol   default C.LM_MAX_ITERS, C.REL_TOL
    prior     None or dict(F, mu); sigma is then the posterior one, from G + F

    Each iteration: derivatives at the current point -> G, g -> one damped step. It stops when
        the overlap passes C.OVERLAP_TARGET    ("overlap_target")
        no lam lowers the objective            ("lambda_exhausted")
        the relative decrease is below rel_tol ("rel_tol")
        max_iters is reached                   ("max_iters")
    Returns the final theta, sigma, info and the per-iteration history."""
    max_iters = C.LM_MAX_ITERS if max_iters is None else max_iters
    rel_tol = C.REL_TOL if rel_tol is None else rel_tol
    inner, s = P["inner"], P["s"]

    def prior_term(vec):
        """(theta - mu)^T F (theta - mu); 0 without a prior."""
        if prior is None:
            return 0.0
        dv = np.asarray(vec, dtype=float) - prior["mu"]
        return float(dv @ prior["F"] @ dv)

    def objective(vec):
        return P["chi2r"](vec) + prior_term(vec)

    cur = project_physical(P["names"], theta0)
    lam, deltas, sigma = C.LAMBDA0, None, np.full(len(P["names"]), np.nan)
    history, n_accept, stop = [], 0, "max_iters"

    for it in range(max_iters):
        # 1. Derivatives, template and residual at the current point. SEF's step search is redone every
        #    C.RECOMPUTE_DELTAS_EVERY iterations; in between, the steps it found are reused.
        if it % C.RECOMPUTE_DELTAS_EVERY == 0:
            deltas = None
        dH, found = P["derivs"](cur, deltas)
        deltas = found if deltas is None else deltas
        h = P["make_h"](cur)
        r = P["residual"](h)

        # 2. The Gauss-Newton system, with the prior added if there is one
        G, g = fisher_and_gradient(P, dH, r)
        if prior is not None:
            G = G + prior["F"]
            g = g - prior["F"] @ (np.asarray(cur, dtype=float) - prior["mu"])
        sigma = sigma_from_fisher(G)            # current 1-sigma widths (posterior ones with a prior)
        c0 = inner(r, r) + prior_term(cur)      # the objective at cur
        overlap = inner(s, h) / np.sqrt(inner(s, s) * inner(h, h))
        rec = dict(it=it, theta=[float(v) for v in cur], overlap=float(overlap), chi2=float(c0), lam=float(lam))
        if prior is not None:
            rec["prior_term"] = prior_term(cur)                # "chi2" above is then chi2 + prior_term
        if overlap > C.OVERLAP_TARGET:
            history.append(rec)
            stop = "overlap_target"
            break

        # 3. One damped step
        nxt, c1, lam, eps = lm_step(P, cur, G, g, c0, lam, objective)
        rel = (c0 - c1) / c0 if nxt is not None else 0.0      # relative decrease of the objective
        rec.update(rel=float(rel), lam_after=float(lam), accepted=nxt is not None, eps=eps)
        history.append(rec)
        print(f"    LM {tag} it {it:>3} lam={lam:.1e} ov={overlap:.12f} chi2={c0:.6e} rel={rel:.1e}"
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
