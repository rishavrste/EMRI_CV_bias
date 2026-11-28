"""Deviation forms built from an SVD of the SuperKludge 1PA rates, and the two quick tests of EMRI_v_3 for them (CPU).

Every 1PA rate divided by its leading PN shape is a cubic in v = p^-1/2. Over a training box (a, chi2, e, v) we
stack these ratios for the four rates, scale each rate to unit rms and take the SVD. The top K right singular
vectors, refitted as one cubic per rate, are the basis b_jX(v); the deviation is

    X += eta * L_X(p, e) * sum_{j=1..K} C_j b_jX(v)          (K free coefficients C_j)

f > 0 rebuilds the basis from perturbed 1PA functions: each of the four PN-order terms of each rate is multiplied
by an independent U(1-f, 1+f), N_DRAW times per (a, chi2, e). f = 0 is the basis of check_models/fit_forms.py.

The basis is learned from the SuperKludge 1PA itself, so it assumes we already know the shape of the correction;
that is why it is not used in the bias study (README.md).

    --rates                       expected coefficients at every grid track            -> results/rates_svd.json
    --dephase --grid G --point P  one trajectory per form at the injection             -> results/dephase_svd_{grid}_idx{p}.json
Run (from this folder):  python svd_forms.py --rates
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "EMRI_v_3"))
import forms_v3 as V                                          # noqa: E402  (shapes, rates, fit, trajectories)
from sk_orders import order_terms                             # noqa: E402  (check_models, on the path via forms_v3)

RES = HERE / "results"

# training box (as check_models/fit_forms.py) and perturbation levels
TRAIN_A = np.linspace(-0.99, 0.99, 23)
TRAIN_CHI2 = np.linspace(0.0, 1.0, 5)
TRAIN_E = np.linspace(0.05, 0.5, 6)
TRAIN_V = np.linspace(31 ** -0.5, 5 ** -0.5, 60)
F_LEVELS = (0.0, 0.2, 0.5, 1.0)
N_DRAW = 4                    # perturbed copies per (a, chi2, e) for f > 0
K_SVD = (3, 4, 5, 6)
SEED = 1


# --- the basis -----------------------------------------------------------------------------------
def training_rows(f, rng):
    """One row per (a, chi2, e[, draw]): the four ratios 1PA_X / L_X over TRAIN_V, side by side."""
    p = TRAIN_V ** -2
    rows = []
    for a in TRAIN_A:
        for chi2 in TRAIN_CHI2:
            for e in TRAIN_E:
                ee = np.full_like(p, e)
                terms = np.array([order_terms(ch, a, p, ee, chi2) for ch in V.CH])      # (rate, PN order, v)
                shape = V.lead_shapes(p, ee)
                for _ in range(1 if f == 0 else N_DRAW):
                    scale = rng.uniform(1 - f, 1 + f, size=(4, 4, 1)) if f > 0 else 1.0
                    rows.append(((terms * scale).sum(axis=1) / shape).ravel())
    return np.array(rows)


def build_basis(f):
    """Cubic coefficients beta[j, rate, power] of the top singular vectors, and the normalised singular values."""
    M = training_rows(f, np.random.default_rng(SEED))
    nv = TRAIN_V.size
    scale = np.array([np.sqrt(np.mean(M[:, k * nv:(k + 1) * nv] ** 2)) for k in range(4)])
    _, sv, Vt = np.linalg.svd(M / np.repeat(scale, nv), full_matrices=False)
    cubic_in_v = np.vander(TRAIN_V, 4, increasing=True)
    beta = np.array([[np.linalg.lstsq(cubic_in_v, Vt[j, k * nv:(k + 1) * nv] * scale[k], rcond=None)[0]
                      for k in range(4)] for j in range(max(K_SVD))])
    return beta, sv / sv[0]


def cubic(b):
    """b[rate, power] as a basis function: g_X(v) = sum_m b[X, m] v^m."""
    return lambda v: np.einsum("cm,mn->cn", b, np.vander(np.atleast_1d(v), 4, increasing=True).T)


def svd_forms(bases):
    """{"SVDf{f}_{K}": form} for every basis f and K in K_SVD (forms_v3 form layout: shape "lead")."""
    return {f"SVDf{f}_{K}": ("lead", [cubic(beta[j]) for j in range(K)]) for f, beta in bases.items() for K in K_SVD}


def all_bases():
    out = {}
    for f in F_LEVELS:
        beta, sv = build_basis(f)
        out[f] = (beta, sv)
        print(f"f={f}: singular values " + " ".join(f"{s:.3e}" for s in sv[:7])
              + "  cumulative energy " + " ".join(f"{c:.6f}" for c in (np.cumsum(sv ** 2) / np.sum(sv ** 2))[:7]),
              flush=True)
    return out


# --- the two tests -------------------------------------------------------------------------------
def run_rates(forms, svs):
    names = list(forms)
    print("max over the four rates of the relative rms remainder\npoint        " + " ".join(f"{n:>11s}" for n in names))
    table = {}
    for grid in ("EMRI", "IMRI"):
        for i in range(25):
            tr = V.load_track(grid, i)
            v, S, target = V.track_inputs(tr, need_0pa=False)
            row = {n: V.fit(forms[n], S["lead"], v, target) for n in names}
            table[f"{grid}_{i}"] = dict(a=tr["a"], **{n: dict(x=list(map(float, r[0])), rel=list(map(float, r[1])))
                                                     for n, r in row.items()})
            print(f"{grid[0]} {i:2d} a={tr['a']:+.1f} " + " ".join(f"{max(row[n][1]):11.4f}" for n in names), flush=True)
    (RES / "rates_svd.json").write_text(json.dumps(dict(singular_values={str(f): list(map(float, sv)) for f, sv in svs.items()},
                                                        points=table), indent=1))


def run_dephase(forms, grid, point):
    from few.trajectory.ode.flux import SuperKludgeFlux
    inj, tr = V.injection(grid, point), V.load_track(grid, point)
    v, S, target = V.track_inputs(tr, need_0pa=False)
    t_eval = np.linspace(0, tr["t"][-1], V.N_T)
    flags = lambda pa1: [inj["chi2"], pa1, 0, 0, 0]         # noqa: E731
    sig = V.phases(inj, SuperKludgeFlux, flags(1), t_eval)
    res = {}
    for name, form in forms.items():
        x, rel = V.fit(form, S["lead"], v, target)
        ph = V.phases(inj, V.make_dev_flux(form, x), flags(0), t_eval)
        res[name] = dict(n_params=len(form[1]), x=list(map(float, x)), rate_rel=list(map(float, rel)), **V.compare(sig, ph))
        d = res[name]
        print(f"{grid} idx{point} {name:12s} ({d['n_params']}) rate rem max {max(d['rate_rel']):.4f}  end dPhi_phi "
              f"{d['end_phi']:+10.4f}  end dPhi_r {d['end_r']:+10.4f}  rms ({d['rms_phi']:.4f}, {d['rms_r']:.4f})",
              flush=True)
    (RES / f"dephase_svd_{grid}_idx{point}.json").write_text(json.dumps(dict(injection=inj, forms=res), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rates", action="store_true")
    ap.add_argument("--dephase", action="store_true")
    ap.add_argument("--grid", choices=("EMRI", "IMRI"))
    ap.add_argument("--point")
    args = ap.parse_args()
    V.branch_check()
    RES.mkdir(exist_ok=True)
    bases = all_bases()
    forms = svd_forms({f: b for f, (b, _) in bases.items()})
    if args.rates:
        run_rates(forms, {f: sv for f, (_, sv) in bases.items()})
    if args.dephase:
        run_dephase(forms, args.grid, args.point)


if __name__ == "__main__":
    main()
