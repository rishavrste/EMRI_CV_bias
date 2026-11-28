"""Flux terms of the injected signal and of the rel_4 best fit, and the deviation coefficients they imply.

The trajectory ODE integrates four rates,

    X = (pdot, edot, Omega_phi, Omega_r).

For every EMRI point we look at them along two trajectories:

    injected signal  (0PA + 1PA)        X = X_0PA + eta * X_1PA(p, e)
    rel_4 best fit   (0PA + deviation)  X = X_0PA + eta * X_0PA * c_X * v,      v = p^(-1/2)

The best-fit parameters (m1, m2, a, p0, e0 and c_p, c_e, c_Omphi, c_Omr) come from fisher_at_best_refit.
The refit did not move any fit, so these are the same as the free fits.

How the two parts are separated: along a trajectory, SuperKludgeFlux (SuperKludge_r @ rel_4) is called twice at
each (p, e), once with the correction switched off (that is X_0PA) and once with it on. "On minus off" is the
correction: the 1PA term for the signal, the deviation term for the best fit. Everything runs on the CPU.

The implied coefficients: if the deviation had to give the injected rate exactly, at every time t, it would need

    c_X(t) = [ (X_0PA + X_1PA)_injected(t) - X_0PA,best(t) ] / [ eta_best * X_0PA,best(t) * v_best(t) ]

with both trajectories sampled at the same t. Its range over t is compared with the fitted c_X.

Run (login node, ~5 s per point):
    python flux_terms.py                  # all points, then the summary
    python flux_terms.py --points 0 3     # some points, then the summary over those
    python flux_terms.py --summary-only   # only the summary, from the saved npz files

Output:
    results/flux_terms/flux_idx{p}.npz    both trajectories: t, p, e, X_0PA, correction; and the implied c_X(t)
    plots/flux_terms_idx{p}.png           per point: 4 x 4 panels (rows below in plot_point)
    results/flux_terms/implied_coeffs.md  range over t of the implied c_X against the fitted c_X, every point
    plots/implied_coeffs.png              the same as a figure
"""
import argparse
import json

import _setup  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config as C  # noqa: E402
from few.trajectory.inspiral import EMRIInspiral  # noqa: E402
from few.trajectory.ode.flux import SuperKludgeFlux  # noqa: E402

HERE = _setup.HERE
OUT = HERE / "results" / "flux_terms"
PLOTS = HERE / "plots"
BEST_DIR = C.OUT_ROOT / "fisher_at_best_refit"        # the best-fit theta of every point

YR = 3.15576e7                                        # seconds per year
MTSUN_SI = 4.925490947641267e-06                      # G M_sun / c^3 in seconds
N_T = 2000                                            # samples along each trajectory
PHYS = ("m1", "m2", "a", "p0", "e0")

RATES = ["pdot", "edot", "Omega_phi", "Omega_r"]
RHS_SLOT = [0, 1, 3, 5]                               # where these four rates sit in the ODE right-hand side
UNITS = ["1/s", "1/s", "rad/s", "rad/s"]
LABELS = [r"$\dot p$", r"$\dot e$", r"$\Omega_\phi$", r"$\Omega_r$"]
COLOR = {"inj": "#2a6fdb", "best": "#e8590c", "implied": "#5f3dc4", "diff": "#495057"}


# ------------------------------------------------------------------------------------------------------------
# SuperKludgeFlux switches and rates
# ------------------------------------------------------------------------------------------------------------
def flux_switches(chi2, with_1pa=False, deviation=None):
    """The additional_args SuperKludgeFlux takes, in its order:
        [chi2, evolve_1PA, evolve_primary, evolve_2PA, deviation_included, c_p, c_e, c_Omphi, c_Omr]
    with_1pa switches the 1PA term on. deviation = [c_p, c_e, c_Omphi, c_Omr] switches the deviation on."""
    if deviation is None:
        return [chi2, int(with_1pa), 0, 0, 0, 0.0, 0.0, 0.0, 0.0]
    return [chi2, int(with_1pa), 0, 0, 1] + list(deviation)


def symmetric_mass_ratio(phys):
    return phys["m1"] * phys["m2"] / (phys["m1"] + phys["m2"]) ** 2


def rates_at(traj, phys, switches, p, e, x):
    """pdot, edot [1/s] and Omega_phi, Omega_r [rad/s] at each (p, e, x), shape (len(p), 4).

    The ODE right-hand side is in units of the total mass M = m1 + m2 (in seconds), so every rate is divided by M.
    pdot and edot carry one more factor eta. Checked against np.gradient of the trajectory (idx0: agree to 1e-5)."""
    func = traj.inspiral_generator.func
    func.add_fixed_parameters(phys["m1"], phys["m2"], phys["a"], additional_args=switches)
    rhs = np.array([func(np.array([pk, ek, xk, 0.0, 0.0, 0.0, 0.0, 0.0]))[RHS_SLOT] for pk, ek, xk in zip(p, e, x)])
    eta = symmetric_mass_ratio(phys)
    M_sec = (phys["m1"] + phys["m2"]) * MTSUN_SI
    return rhs * np.array([eta, eta, 1.0, 1.0]) / M_sec


def rates_along_trajectory(traj, phys, switches_on, switches_off, T):
    """Integrate the trajectory with the correction on, then split the rate at each sample into
    X0 (correction off) and dX = (correction on) - (correction off), both at the same (p, e).

    The trajectory is sampled at N_T times from 0 to 0.999 T, so two calls with the same T share the same t."""
    t_grid = np.linspace(0.0, 0.999 * T * YR, N_T)
    # x0 = 1: equatorial prograde orbits
    t, p, e, x = traj(phys["m1"], phys["m2"], phys["a"], phys["p0"], phys["e0"], 1.0, *switches_on, T=T,
                      new_t=t_grid, upsample=True)[:4]
    X0 = rates_at(traj, phys, switches_off, p, e, x)
    X_full = rates_at(traj, phys, switches_on, p, e, x)
    return dict(t=t, p=p, e=e, X0=X0, dX=X_full - X0)


# ------------------------------------------------------------------------------------------------------------
# One point: both trajectories and the implied coefficients
# ------------------------------------------------------------------------------------------------------------
def flux_terms(traj, point):
    """Everything for one point. Returns a dict with the two trajectories ("inj", "best"), the parameters and
    the implied c_X(t), shape (N_T, 4)."""
    # The injection, from the signal table
    row = C.signal_row(point)
    phys_inj = {n: float(row[C.COL[n]]) for n in PHYS}
    chi2 = float(row[C.COL["chi2"]])                  # secondary spin, the same in signal and template
    T = float(row[C.COL["T"]])                        # observation time [yr]

    # The best fit, from its Fisher file
    fit = json.loads((BEST_DIR / f"fisher_{C.point_label(point)}.json").read_text())
    theta = dict(zip(fit["names"], fit["theta"]))
    phys_best = {n: theta[n] for n in PHYS}
    coeffs = {n: theta[n] for n in C.DEV_SLOTS}

    # Signal: 1PA on. Best fit: deviation on. Both are split against plain 0PA.
    zero_pa = flux_switches(chi2)
    inj = rates_along_trajectory(traj, phys_inj, flux_switches(chi2, with_1pa=True), zero_pa, T)
    best = rates_along_trajectory(traj, phys_best, flux_switches(chi2, deviation=list(coeffs.values())), zero_pa, T)
    assert np.allclose(inj["t"], best["t"]), "the two trajectories are not on the same t grid"

    # The c_X(t) that would make the best fit's rate equal the injected rate at each t
    v_best = best["p"] ** -0.5
    injected_total = inj["X0"] + inj["dX"]
    c_implied = (injected_total - best["X0"]) / (symmetric_mass_ratio(phys_best) * best["X0"] * v_best[:, None])

    return dict(point=point, phys_inj=phys_inj, phys_best=phys_best, coeffs=coeffs, inj=inj, best=best,
                c_implied=c_implied)


def save(R):
    """-> results/flux_terms/flux_idx{p}.npz: inj_t, inj_p, inj_e, inj_X0, inj_dX, the same with best_, c_implied,
    and the parameters as JSON in meta."""
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = {f"{which}_{k}": v for which in ("inj", "best") for k, v in R[which].items()}
    meta = json.dumps({k: R[k] for k in ("point", "phys_inj", "phys_best", "coeffs")})
    np.savez(OUT / f"flux_{C.point_label(R['point'])}.npz", rates=RATES, units=UNITS, c_implied=R["c_implied"],
             meta=meta, **arrays)


def plot_point(R):
    """4 x 4 panels, one column per rate:
        row 0  |X_0PA| and |correction| of both trajectories
        row 1  correction / own X_0PA
        row 2  (best-fit total - injected total) / injected total, at the same t
        row 3  implied c_X(t), with the fitted c_X as a horizontal line"""
    inj, best = R["inj"], R["best"]
    t_yr = inj["t"] / YR                              # the same t for both
    fig, ax = plt.subplots(4, 4, figsize=(17, 13.5), sharex=True)
    for j in range(4):
        X0_i, dX_i = inj["X0"][:, j], inj["dX"][:, j]
        X0_b, dX_b = best["X0"][:, j], best["dX"][:, j]

        a = ax[0, j]
        a.plot(t_yr, abs(X0_i), color=COLOR["inj"], lw=2, label="injected: 0PA")
        a.plot(t_yr, abs(X0_b), color=COLOR["best"], lw=2, ls=(0, (6, 3)), label="best fit: 0PA")
        a.plot(t_yr, abs(dX_i), color=COLOR["inj"], lw=1.4, ls=":", label="injected: 1PA term")
        a.plot(t_yr, abs(dX_b), color=COLOR["best"], lw=1.4, ls="-.", label="best fit: deviation term")
        a.set_yscale("log")
        a.set_title(f"{LABELS[j]}  [{UNITS[j]}]", fontsize=12)

        a = ax[1, j]
        a.plot(t_yr, dX_i / X0_i, color=COLOR["inj"], lw=2, label=r"injected: 1PA term / $X_{0PA}$")
        a.plot(t_yr, dX_b / X0_b, color=COLOR["best"], lw=2, ls=(0, (6, 3)), label=r"best fit: deviation / $X_{0PA}$")

        a = ax[2, j]
        total_i, total_b = X0_i + dX_i, X0_b + dX_b
        a.plot(t_yr, (total_b - total_i) / total_i, color=COLOR["diff"], lw=2)
        a.axhline(0, color="#adb5bd", lw=0.8)

        a = ax[3, j]
        name = C.DEV_SLOTS[j]
        a.plot(t_yr, R["c_implied"][:, j], color=COLOR["implied"], lw=2, label="implied c(t)")
        a.axhline(R["coeffs"][name], color=COLOR["best"], lw=1.4, ls=(0, (6, 3)), label="best-fit c")
        a.set_title(name, fontsize=10)
        a.set_xlabel("t [yr]")

        for a in ax[:, j]:
            a.grid(alpha=0.25, lw=0.6)

    ax[0, 0].set_ylabel("|rate|")
    ax[1, 0].set_ylabel("correction / own 0PA rate")
    ax[2, 0].set_ylabel("(best-fit total - injected total)\n/ injected total, same t")
    ax[3, 0].set_ylabel("implied c_X(t):\n(inj 0PA+1PA - best 0PA)\n/ (eta X_0PA,best v)")
    for r in (0, 1, 3):
        ax[r, 0].legend(fontsize=8.5, loc="best")

    P, c = R["phys_inj"], R["coeffs"]
    fig.suptitle(f"EMRI idx{R['point']} (a = {P['a']:+.1f}, e0 = {P['e0']:.1f}, p0 = {P['p0']:.3f}): "
                 f"1PA signal vs 0PA + REL4_1 best fit (c_p {c['c_p']:.3g}, c_e {c['c_e']:.3g}, "
                 f"c_Omphi {c['c_Omphi']:.3g}, c_Omr {c['c_Omr']:.3g})", fontsize=12.5)
    fig.tight_layout()
    PLOTS.mkdir(parents=True, exist_ok=True)
    path = PLOTS / f"flux_terms_{C.point_label(R['point'])}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"-> {path}", flush=True)


# ------------------------------------------------------------------------------------------------------------
# Summary over points, from the saved npz files
# ------------------------------------------------------------------------------------------------------------
def summarise(points):
    """For each point: min, median and max over t of the implied c_X, next to the fitted c_X.
    -> results/flux_terms/implied_coeffs.md and plots/implied_coeffs.png"""
    lines = [
        "# Implied REL4_1 coefficients from the fluxes",
        "",
        "c_X(t) = ((X_0PA + X_1PA)_injected(t) - X_0PA,best(t)) / (eta_best X_0PA,best(t) v_best(t)),  "
        "v = p^-1/2, both trajectories at the same t (0 - 0.999 T). `flux_terms.py`.",
        "",
        "| point | a | e0 | " + " | ".join(f"{n} implied [min, median, max] | {n} fit" for n in C.DEV_SLOTS) + " |",
        "|---|---|---|" + "---|---|" * 4,
    ]
    rows, all_c = [], []
    for p in points:
        d = np.load(OUT / f"flux_{C.point_label(p)}.npz")
        meta, c = json.loads(str(d["meta"])), d["c_implied"]
        q = np.percentile(c, [0, 50, 100], axis=0)    # (min, median, max) x 4 coefficients
        rows.append((p, meta, q))
        all_c.append(c)
        cells = " | ".join(f"[{q[0, j]:.3g}, {q[1, j]:.3g}, {q[2, j]:.3g}] | {meta['coeffs'][n]:.3g}"
                           for j, n in enumerate(C.DEV_SLOTS))
        lines.append(f"| idx{p} | {meta['phys_inj']['a']:+.1f} | {meta['phys_inj']['e0']:.1f} | {cells} |")

    all_c = np.concatenate(all_c)
    lines += ["", "Over all points and times: " + ", ".join(
        f"{n} [{all_c[:, j].min():.3g}, {all_c[:, j].max():.3g}]" for j, n in enumerate(C.DEV_SLOTS))]
    (OUT / "implied_coeffs.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

    # Figure: one panel per coefficient, the implied range over t as a bar and the fit as a diamond
    fig, ax = plt.subplots(1, 4, figsize=(18, 5.2))
    x = np.arange(len(rows))
    for j, n in enumerate(C.DEV_SLOTS):
        q = np.array([r[2][:, j] for r in rows])
        fitted = [r[1]["coeffs"][n] for r in rows]
        a = ax[j]
        a.vlines(x, q[:, 0], q[:, 2], color=COLOR["implied"], lw=3, label="implied c(t): range over t")
        a.plot(x, q[:, 1], "o", color=COLOR["implied"], ms=5, label="implied: median over t")
        a.plot(x, fitted, "D", color=COLOR["best"], ms=6, mfc="none", mew=1.6, label="best-fit c")
        a.set_xticks(x, [f"{r[0]}" for r in rows], fontsize=8)
        a.set_xlabel("point (idx)")
        a.set_title(n)
        a.grid(alpha=0.25, lw=0.6)
    ax[0].legend(fontsize=8.5)
    fig.suptitle("REL4_1 coefficients implied by the fluxes (injected 0PA+1PA vs best-fit 0PA, same t) "
                 "and the fitted ones", fontsize=12.5)
    fig.tight_layout()
    path = PLOTS / "implied_coeffs.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"-> {path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", nargs="*", default=list(C.POINTS))
    ap.add_argument("--summary-only", action="store_true", help="only the table/plot from the saved npz files")
    args = ap.parse_args()
    if not args.summary_only:
        traj = EMRIInspiral(func=SuperKludgeFlux)
        for point in args.points:
            R = flux_terms(traj, point)
            save(R)
            plot_point(R)
    summarise(args.points)


if __name__ == "__main__":
    main()
