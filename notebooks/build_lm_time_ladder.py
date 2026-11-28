"""Build and execute notebooks/lm_time_ladder.ipynb."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

OUT = Path("/nfs/home/svu/e1583490/EMRI_CV_bias/notebooks/lm_time_ladder.ipynb")
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Finding the best-fit template: the damped LM climb, with and without a time ladder

This notebook explains how we find the maximum-likelihood (best-fit) point of a deliberately imperfect template
against a noise-free signal, as used in our systematic-bias studies (1PA SuperKludge signal, 0PA + deviation
templates, LISA 2nd-generation TDI A and E). It covers

1. the iteration itself: an iterated Cutler–Vallisneri (Gauss–Newton) step with Levenberg–Marquardt damping;
2. why a climb over the full observation time can stall far from the best fit;
3. the **time ladder**: climbing at shorter observation times first and extending step by step;
4. what this looks like in real runs (IMRI, a = +0.9).

Sections 2–3 use a small toy chirp that runs anywhere in a second. Section 4 reads stored histories of the real GPU
runs from `lm_ladder_histories.json` (next to this notebook); the waveform code itself is not needed.
""")

md(r"""
## 1. What is being minimised

With the noise-weighted inner product (A and E channels, one-sided PSD $S_\alpha$, DC bin dropped)

$$\langle a|b\rangle = 4\,\mathrm{Re}\sum_{\alpha\in\{A,E\}}\int \frac{\tilde a_\alpha^*(f)\,\tilde b_\alpha(f)}{S_\alpha(f)}\,df ,$$

signal $s$ and template $h(\theta)$, the fit minimises

$$\chi^2(\theta) = \langle s-h(\theta)\,|\,s-h(\theta)\rangle ,\qquad
\mathcal O(\theta) = \frac{\langle s|h\rangle}{\sqrt{\langle s|s\rangle\langle h|h\rangle}} .$$

For a noise-free signal, $\chi^2 \approx 2\,\mathrm{SNR}^2(1-\mathcal O)$, so we report the overlap
$\mathcal O$ (or the mismatch $1-\mathcal O$). The best fit $\theta_\mathrm{best}$ minus the injection is the
systematic bias.
""")

md(r"""
## 2. One LM iteration

Linearise the template around the current point, $h(\theta+\delta)\approx h(\theta)+\delta_i\,\partial_i h$:

$$\chi^2(\theta+\delta) \approx \chi^2(\theta) - 2\,\delta\cdot g + \delta^\mathsf T\Gamma\,\delta ,\qquad
\Gamma_{ij}=\langle\partial_i h|\partial_j h\rangle\ \text{(Fisher matrix)},\quad
g_i=\langle\partial_i h\,|\,s-h\rangle .$$

* **Undamped step** $\Gamma\delta=g$: this is exactly the Cutler–Vallisneri bias formula $\Delta\theta=\Gamma^{-1}\langle\partial h|s-h\rangle$.
  One step is the linear (CV) estimate; iterating it is Gauss–Newton.
* **Damped step** (Levenberg–Marquardt, Marquardt scaling):
  $$\left(\Gamma+\lambda\,\mathrm{diag}\,\Gamma\right)\delta = g .$$
  $\lambda\to0$ gives the full CV step; large $\lambda$ gives a short step along the gradient, each parameter scaled by its own Fisher diagonal.

**Accept or reject.** The quadratic model predicts a decrease $L=2\,\delta\cdot g-\delta^\mathsf T\Gamma\delta = \delta\cdot(g+\lambda\,\mathrm{diag}\Gamma\,\delta)$.
One waveform evaluation gives the actual decrease $A=\chi^2(\theta)-\chi^2(\theta+\delta)$; the gain ratio is $\rho=A/L$.

* $\rho>0$: accept, and update $\lambda$ by Nielsen's rule $\lambda\leftarrow\lambda\,\max\!\left(\tfrac13,\,1-(2\rho-1)^3\right)$:
  $\rho=1$ (model exact) → $\lambda/3$; $\rho=\tfrac12$ → unchanged; $\rho\to0^+$ → $2\lambda$.
* $\rho\le0$: reject, $\lambda\leftarrow10\lambda$, and retry from the same point (up to 30 tries, then one restart from $\lambda_0$).

**Derivatives** $\partial_i h$ come from StableEMRIFisher (`deriv_type="stable"`); its step sizes are re-searched every 3 iterations.
Physical parameters are clipped to a box ($|a|\le0.999$, $0\le e_0\le0.99$, …).

**Stops** (whichever comes first): overlap $>1-10^{-10}$ (`overlap_target`); relative decrease $A/\chi^2<10^{-9}$ (`rel_tol`);
no $\lambda$ lowers $\chi^2$ (`lambda_exhausted`, the usual end once the climb is at its optimum to numerical precision); 1000 iterations.

| setting | value |
|---|---|
| $\lambda_0$, $\lambda_\min$, $\lambda_\max$ | $10^{-6}$, $10^{-12}$, $10^{8}$ |
| $\lambda$ factor on reject | 10 (up to 30 tries, then one restart) |
| max iterations | 1000 |
| `rel_tol` | $10^{-9}$ |
| overlap target | $1-10^{-10}$ |
| derivative step re-search | every 3 iterations |

(The code is `rel5_lm/lm.py`; values from `EMRI_REL5_LM/config.py`, `IMRI_REL5_LM/config.py`.)
""")

code(r"""
import json
import numpy as np
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1b9e77", "#52514e"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6})


def lm_climb(model, deriv, s, t, theta0, lam0=1e-6, max_iters=300, rel_tol=1e-12, up=10.0, max_inner=30):
    # The same algorithm as rel5_lm/lm.py, for a template sampled on t with a white-noise inner product.
    ip = lambda a, b: float(a @ b) / len(t)
    theta, lam, hist = np.array(theta0, float), lam0, []
    for it in range(max_iters):
        h = model(theta, t)
        r = s - h
        dH = deriv(theta, t)
        G = np.array([[ip(a, b) for b in dH] for a in dH])         # Fisher matrix
        g = np.array([ip(a, r) for a in dH])                       # CV gradient
        c0 = ip(r, r)
        ov = ip(s, h) / np.sqrt(ip(s, s) * ip(h, h))
        hist.append(dict(it=it, overlap=ov, chi2=c0, lam=lam, theta=theta.copy()))
        if ov > 1 - 1e-12:
            return theta, hist, "overlap_target"
        dvec = np.diag(G)
        for _ in range(max_inner):
            delta = np.linalg.solve(G + lam * np.diag(dvec), g)    # damped CV step
            predicted = delta @ (g + lam * dvec * delta)
            c1 = ip(s - model(theta + delta, t), s - model(theta + delta, t))
            gain = (c0 - c1) / predicted if predicted > 0 else -1.0
            if gain > 0:                                           # accept, Nielsen update
                lam = max(lam * max(1 / 3, 1 - (2 * gain - 1) ** 3), 1e-12)
                break
            lam = min(lam * up, 1e8)                               # reject: damp harder
        else:
            return theta, hist, "lambda_exhausted"
        theta = theta + delta
        if (c0 - c1) / c0 < rel_tol:
            return theta, hist, "rel_tol"
    return theta, hist, "max_iters"
""")

md(r"""
## 3. A toy chirp: where the full-length climb stalls

A unit-amplitude chirp $h(t)=\cos\!\big(2\pi(f_0t+\tfrac12\dot f\,t^2)+\phi_0\big)$, $0\le t\le T$, white noise.
The injection is $(f_0,\dot f,\phi_0)=(20,\,60,\,0.3)$ (arbitrary units, about 50 cycles in $T=1$); the climb starts at
$(21.5,\,54,\,0.8)$: the start's phase drifts away from the signal's over the span, by about 1.5 cycles at the end.
""")

code(r"""
INJ = np.array([20.0, 60.0, 0.3])
START = np.array([21.5, 54.0, 0.8])


def chirp(th, t):
    f0, fd, ph = th
    return np.cos(2 * np.pi * (f0 * t + 0.5 * fd * t ** 2) + ph)


def chirp_derivs(th, t):
    f0, fd, ph = th
    s = -np.sin(2 * np.pi * (f0 * t + 0.5 * fd * t ** 2) + ph)
    return [s * 2 * np.pi * t, s * np.pi * t ** 2, s]


def grid(T, n_per_unit=4000):
    return np.linspace(0, T, int(n_per_unit * T))


t1 = grid(1.0)
th_full, hist_full, stop_full = lm_climb(chirp, chirp_derivs, chirp(INJ, t1), t1, START)
print(f"full T = 1: overlap {hist_full[0]['overlap']:.3f} -> {hist_full[-1]['overlap']:.6f} "
      f"after {len(hist_full)} iterations ({stop_full})")
print("   ends at f0, fdot, phi0 =", np.round(th_full, 4), "  (injection", INJ, ")")
""")

md(r"""
The climb does exactly what it should: every accepted step lowers $\chi^2$. But it ends on a **secondary maximum**
of the overlap, with the template locked a whole number of cycles away from the signal over part of the band.
A local optimiser cannot leave such a point: there $g=0$, so the damped step vanishes for every $\lambda$.

The reason is the shape of the likelihood. The overlap oscillates in $\dot f$ with a period set by the phase
$\pi\dot f\,T^2$ accumulated by the end of the signal, so the basin around the true point narrows like $1/T^2$.
Shortening $T$ widens it:
""")

code(r"""
fd_axis = np.linspace(50, 70, 801)
fig, ax = plt.subplots(figsize=(8, 3.4))
for T, color in ((1.0, BLUE), (0.5, ORANGE), (0.3, GREEN)):
    t = grid(T)
    s = chirp(INJ, t)
    ov = [float(s @ chirp([INJ[0], fd, INJ[2]], t)) / float(s @ s) for fd in fd_axis]
    ax.plot(fd_axis, ov, color=color, lw=1.6, label=f"T = {T:g}")
ax.axvline(INJ[1], color=GREY, lw=0.8, ls="--")
ax.axvline(START[1], color=GREY, lw=0.8, ls=":")
ax.text(START[1], 1.02, " start", color=GREY, fontsize=8, va="bottom")
ax.set_xlabel("fdot (f0, phi0 at the injection)")
ax.set_ylabel("overlap")
ax.set_title("1D slice of the overlap: the basin around the injection widens as T shrinks", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
plt.show()
""")

md(r"""
## 4. The time ladder

Instead of climbing at the full $T$ straight away, climb at a shorter $T_1$ (wide basin), then use that result as the
start at $T_2>T_1$, and so on up to the full $T$. Each **rung** is an ordinary LM climb; only the data span changes.
Because each rung starts close to its own optimum, the later rungs need only a few iterations.
""")

code(r"""
ladder = (0.3, 0.5, 0.75, 1.0)
theta, rungs = START.copy(), []
for T in ladder:
    t = grid(T)
    theta, hist, stop = lm_climb(chirp, chirp_derivs, chirp(INJ, t), t, theta)
    rungs.append((T, hist))
    print(f"rung T = {T:<4g}: overlap {hist[0]['overlap']:.4f} -> {hist[-1]['overlap']:.12f} "
          f"in {len(hist)} iterations ({stop})")
print("ladder ends at f0, fdot, phi0 =", np.round(theta, 6))

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.semilogy([h["it"] for h in hist_full], [max(1 - h["overlap"], 1e-16) for h in hist_full], "-o", ms=3,
            color=BLUE, lw=1.4, label="full T = 1 from the start")
k0 = 0
for T, hist in rungs:
    its = [k0 + h["it"] for h in hist]
    ax.semilogy(its, [max(1 - h["overlap"], 1e-16) for h in hist], "-o", ms=3, color=ORANGE, lw=1.4,
                label="ladder" if k0 == 0 else None)
    k0 = its[-1] + 1
ax.annotate("rung T = 0.3", (0, 1 - rungs[0][1][0]["overlap"]), fontsize=8, color=GREY, xytext=(6, -12),
            textcoords="offset points")
ax.annotate("rungs T = 0.5, 0.75, 1:\nalready converged (1 iteration each)", (k0 - 3, 1e-16), fontsize=8, color=GREY,
            xytext=(10, 20), textcoords="offset points")
ax.set_xlabel("iteration (ladder: counted across rungs)")
ax.set_ylabel("1 - overlap (at that rung's T)")
ax.set_title("Toy chirp: full-length climb vs time ladder", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
plt.show()
""")

md(r"""
## 5. Real runs: IMRI, a = +0.9

Template 0PA + REL5_1 deviation (14 parameters), signal 1PA, IMRI grid ($m_1=10^6$, $m_2=10^3$, full $T=1$ yr, the
signal runs to just before plunge). The start (seed) is the injection with the deviation coefficients from a CPU
phase fit.

At $a=+0.9$ the seed's phase error piles up in the last few per cent before plunge, where the frequency
evolves fastest: the seed overlap is only 0.39–0.54 over the full year, but 0.990–0.999 over the first 95 %. The
**full** arm (one climb at $T=1$) stalls on a secondary maximum at $\mathcal O\approx0.75$–$0.89$, far below even
the plain 0PA best fit. The **ladder** arm climbs at $T=0.95, 0.975, 0.99, 1.0$ yr, each rung from the previous
rung's result.
""")

code(r"""
D = json.load(open("lm_ladder_histories.json"))
print(f"{'point':6s} {'e0':>4s} | {'0PA best':>10s} | {'full: start -> end':>24s} {'iters':>5s} | "
      f"{'ladder: end':>12s} {'iters':>5s}")
for name, p in D["points"].items():
    f, lad = p["full"], p["ladder"]
    n_lad = sum(r["info"]["n_iter"] for r in lad)
    print(f"{name:6s} {p['e0']:4.1f} | {p['floor_0pa_overlap']:10.7f} | {f['start_overlap']:10.6f} -> "
          f"{f['final_overlap']:10.6f} {f['info']['n_iter']:5d} | {lad[-1]['final_overlap']:12.9f} {n_lad:5d}")
print()
for name, p in D["points"].items():
    print(name, "ladder rungs:", "; ".join(f"T={r['T']:g}: {r['start_overlap']:.6f} -> {r['final_overlap']:.9f} "
                                          f"({r['info']['n_iter']} it, {r['info']['stop_reason']})" for r in p["ladder"]))
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
name = "idx14"                                   # a = +0.9, e0 = 0.3; the other points look the same
p = D["points"][name]
ax = axes[0]
f = p["full"]["history"]
ax.semilogy([h["it"] for h in f], [1 - h["overlap"] for h in f], color=BLUE, lw=1.4, label="full (T = 1 yr)")
k0 = 0
for r in p["ladder"]:
    its = [k0 + h["it"] for h in r["history"]]
    ax.semilogy(its, [1 - h["overlap"] for h in r["history"]], color=ORANGE, lw=1.4,
                label="ladder" if k0 == 0 else None)
    ax.annotate(f"T={r['T']:g}", (its[0], 1 - r["history"][0]["overlap"]), fontsize=8, color=GREY,
                xytext=(2, 6), textcoords="offset points")
    k0 = its[-1] + 1
ax.axhline(1 - p["floor_0pa_overlap"], color=GREY, lw=0.8, ls="--")
ax.text(ax.get_xlim()[1], 1 - p["floor_0pa_overlap"], "0PA best fit ", ha="right", va="bottom", fontsize=8, color=GREY)
ax.set_xlabel("iteration (ladder: counted across rungs)")
ax.set_ylabel("1 - overlap (at that rung's T)")
ax.set_title(f"{name} (a = {p['a']:+.1f}, e0 = {p['e0']:.1f}): mismatch", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)

ax = axes[1]
ax.semilogy([h["it"] for h in f], [h["lam"] for h in f], color=BLUE, lw=1.4, label="full")
k0 = 0
for r in p["ladder"]:
    its = [k0 + h["it"] for h in r["history"]]
    ax.semilogy(its, [h["lam"] for h in r["history"]], color=ORANGE, lw=1.4, label="ladder" if k0 == 0 else None)
    k0 = its[-1] + 1
ax.set_xlabel("iteration")
ax.set_ylabel("damping lambda (before the step)")
ax.set_title("damping: low while steps work; it shoots up when no step helps (end of each climb)", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.show()
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 3.6))
names = list(D["points"])
x = np.arange(len(names))
full_mm = [1 - D["points"][n]["full"]["final_overlap"] for n in names]
lad_mm = [1 - D["points"][n]["ladder"][-1]["final_overlap"] for n in names]
floor = [1 - D["points"][n]["floor_0pa_overlap"] for n in names]
ax.semilogy(x, full_mm, "o", ms=8, color=BLUE, label="full arm, end")
ax.semilogy(x, lad_mm, "s", ms=8, color=ORANGE, label="ladder arm, end")
ax.semilogy(x, floor, "_", ms=18, mew=2, color=GREY, label="0PA best fit (no deviation)")
ax.set_xticks(x, [f"{n}\ne0={D['points'][n]['e0']:.1f}" for n in names])
ax.set_ylabel("1 - overlap at T = 1 yr")
ax.set_title("IMRI, a = +0.9: final mismatch of the two arms", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
plt.show()
""")

md(r"""
## 6. How the two arms are used in the pipeline

* **full** — one LM climb at the full observation time from the seed (EMRI $T=2.5$ yr, IMRI $T=1$ yr).
* **ladder** — rungs EMRI $T=2.2,2.3,2.4,2.45,2.47,2.5$ yr; IMRI $T=0.95,0.975,0.99,1.0$ yr. Each rung is a full LM climb
  (same settings as above) and starts from the previous rung's best fit; the response and inner product are rebuilt
  for each $T$. Only the last rung is the arm's result.
* The ladder runs **only if the full arm ends below the 0PA best-fit overlap**. A template with extra deviation
  parameters contains 0PA (all coefficients 0), so ending below the 0PA overlap can only mean the climb is stuck.
  Of the two arms the higher-overlap one is the fit used afterwards.
* The same applies to the prior arms (a Gaussian prior on the deviation coefficients adds $F$ to $\Gamma$ and
  $-F(\theta-\mu)$ to $g$; the gain ratio then uses $\chi^2+(\theta-\mu)^\mathsf TF(\theta-\mu)$): `<prior>` at full $T$,
  then `<prior>_ladder` if needed.
* Every accepted step rewrites the result JSON, so a walltime kill leaves the latest point.

**Notes**

* Each rung usually ends with `lambda_exhausted`: no damping lowers $\chi^2$ any further, i.e. converged to the
  precision of the derivatives and the waveform.
* The ladder's last rung reaches $1-\mathcal O\approx10^{-7}$–$10^{-6}$ at $a=+0.9$, not the $10^{-10}$ target: this is the floor of
  the template (the deviation cannot absorb all of the 1PA physics), not a stall — it is about 1000–3000× below the 0PA mismatch.
* The rungs stay close to the full $T$ (the last 5 % for IMRI) because that is where the phase error of the start
  sits; in the toy the error is spread over the whole signal, so the ladder starts much shorter.
* The ladder is not a global optimiser: it helps when the start is wrong mainly late in the signal. Where it still
  ends on a secondary maximum, other starts (or a Nelder–Mead escape) are needed.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                                 "language": "python"}})
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}}).execute()
nbf.write(nb, OUT)
print("wrote", OUT)
