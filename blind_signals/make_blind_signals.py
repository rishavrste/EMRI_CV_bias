#!/usr/bin/env python3
"""Four blind EMRI signals for emri_search_integration/blind/inbox.

0PA h+ in the SSB frame (no LISA response), 1, 2, 3 and 4 yr to plunge, SNR 50, dt = 10 s, with LISASens noise:
the recipe of emri-freq-extraction/scripts/make_0pa_emri_data.py, whose functions are used here. The source
parameters are off the EMRI grid and drawn from SOURCE_SEED (draw_sources).

Writes
    inbox/blind_{1..4}.npz      t, h (signal + noise), dt and nothing else
    blind_parameters.txt        the true parameters, HERE, not in the inbox

    python make_blind_signals.py --draw-only    # CPU: draw, solve p0, print; writes nothing
    python make_blind_signals.py                # GPU: make the files (batch_blind.sh)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/svu/e1583490/emri-freq-extraction/scripts")
import make_0pa_emri_data as gen  # noqa: E402

HERE = Path(__file__).resolve().parent
INBOX = Path("/home/svu/e1583490/emri_search_integration/blind/inbox")
TRUTH_FILE = HERE / "blind_parameters.txt"

SOURCE_SEED = 618033988
TARGET_SNR = 50.0
LENGTHS_YR = (1.0, 2.0, 3.0, 4.0)
# One bin per signal, so that the four cover the range; which signal gets which bin is drawn.
A_BINS = ((-0.95, -0.45), (-0.45, 0.05), (0.05, 0.55), (0.55, 0.95))
E0_BINS = ((0.05, 0.20), (0.20, 0.35), (0.35, 0.50), (0.50, 0.65))
M1_RANGE = (8e5, 1.2e6)         # log-uniform, close to the 1e6 + 10 of the earlier signals
M2_RANGE = (8.0, 12.0)          # log-uniform


# --- sources ---------------------------------------------------------------
def log_uniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def draw_angles(rng):
    """Isotropic sky and spin directions, uniform phases."""
    angle = lambda: float(rng.uniform(0.0, 2 * np.pi))
    polar = lambda: float(np.arccos(rng.uniform(-1.0, 1.0)))
    return dict(qS=polar(), phiS=angle(), qK=polar(), phiK=angle(),
                Phi_phi0=angle(), Phi_theta0=angle(), Phi_r0=angle())


def draw_sources():
    """Four source dicts (no p0, no dist), each with its length T and noise seed."""
    rng = np.random.default_rng(SOURCE_SEED)
    a_bins, e_bins, lengths = (rng.permutation(4) for _ in range(3))
    cases = []
    for k in range(4):
        source = dict(m1=log_uniform(rng, *M1_RANGE), m2=log_uniform(rng, *M2_RANGE),
                      a=float(rng.uniform(*A_BINS[a_bins[k]])), e0=float(rng.uniform(*E0_BINS[e_bins[k]])),
                      xI0=1.0, **draw_angles(rng))
        cases.append(dict(name=f"blind_{k + 1}", T=LENGTHS_YR[lengths[k]], source=source,
                          noise_seed=int(rng.integers(1e6, 1e9))))
    return cases


def solve_trajectory(case):
    """Point the generator at this source, then p0 for a plunge at T, the plunge time and the true f_r, f_phi."""
    gen.SOURCE, gen.T_YR, gen.TARGET_SNR, gen.SEED = case["source"], case["T"], TARGET_SNR, case["noise_seed"]
    p0 = gen.solve_p0()
    out = gen.trajectory(p0)
    t_truth, f_r, f_phi = gen.true_frequencies(out)
    case.update(p0=p0, t_plunge=float(out[0][-1]), e_final=float(out[2][-1]),
                f_phi=(f_phi[0], f_phi[-1]), f_r=(f_r[0], f_r[-1]))


# --- the signal ------------------------------------------------------------
def make_signal(case, waveform):
    """Signal scaled to the SNR plus noise; t, h, dt to the inbox. Keeps dist and the SNRs in case."""
    params, h_dev, psd_dev, mask_dev = gen.scaled_h_plus(waveform, case["p0"])
    h, psd, mask = gen.to_host(h_dev)[0], gen.to_host(psd_dev)[0], gen.to_host(mask_dev)
    noise = gen.noise_time_series(np.random.default_rng(case["noise_seed"]), psd, mask, h.size)
    data = h + noise

    snr = gen.snr_of(h_dev, psd_dev, mask_dev)
    matched = float(gen.inner_product(gen.xp.asarray(data)[None, :], h_dev, psd_dev, gen.DT, freq_mask=mask_dev,
                                      use_gpu=gen.use_gpu)) / snr
    case.update(dist=params["dist"], snr=snr, matched=matched, n=h.size)
    np.savez_compressed(INBOX / f"{case['name']}.npz", t=np.arange(h.size) * gen.DT, h=data, dt=gen.DT)


# --- the text file ---------------------------------------------------------
def describe(case):
    s = case["source"]
    rows = [("T [yr, start to plunge]", case["T"]), ("plunge [s]", case["t_plunge"])]
    rows += [("m1 [Msun]", s["m1"]), ("m2 [Msun]", s["m2"]), ("a", s["a"]), ("p0", case["p0"]), ("e0", s["e0"]),
             ("xI0", s["xI0"]), ("dist [Gpc]", case.get("dist"))]
    rows += [(n, s[n]) for n in ("qS", "phiS", "qK", "phiK", "Phi_phi0", "Phi_theta0", "Phi_r0")]
    rows += [("e at plunge", case["e_final"]),
             ("f_phi start, plunge [Hz]", case["f_phi"]), ("f_r start, plunge [Hz]", case["f_r"]),
             ("SNR of h+ (optimal)", case.get("snr")), ("matched-filter SNR with noise", case.get("matched")),
             ("samples", case.get("n")), ("noise seed", case["noise_seed"])]

    def show(v):
        if isinstance(v, tuple):
            return ", ".join(f"{x:.10e}" for x in v)
        return f"{v:.12g}" if isinstance(v, float) else str(v)
    return "\n".join([f"{case['name']}.npz"] + [f"  {k:32s} {show(v)}" for k, v in rows])


def write_truth(cases, branch):
    head = ["TRUE PARAMETERS OF THE BLIND EMRI SIGNALS  (do not copy into the inbox)",
            f"files: {INBOX}/blind_*.npz  (t, h = signal + noise, dt; nothing else)",
            "signal: h+ in the SSB frame, no LISA response, 0PA SuperKludge (1PA, 2PA, deviation, environment off), "
            f"SuperKludge_r @ {branch}",
            f"dt = {gen.DT} s, SNR {TARGET_SNR:g} with LISASens and f > {gen.F_MIN} Hz; stationary Gaussian noise from "
            "the same PSD, band-limited to f > that",
            f"a < 0 is retrograde (xI0 = +1); frequencies use M = m1 + m2; made by make_blind_signals.py, "
            f"SOURCE_SEED {SOURCE_SEED}", ""]
    TRUTH_FILE.write_text("\n".join(head) + "\n" + "\n\n".join(describe(c) for c in cases) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draw-only", action="store_true", help="draw and solve the trajectories, write nothing")
    args = ap.parse_args()

    branch = gen.sk_branch()
    if branch not in gen.SK_BRANCHES_0PA:
        raise RuntimeError(f"expected one of {gen.SK_BRANCHES_0PA}, found {branch}")
    cases = draw_sources()
    waveform = None if args.draw_only else gen.build_ssb()
    for case in cases:
        solve_trajectory(case)
        if waveform is not None:
            make_signal(case, waveform)
        print(describe(case) + "\n", flush=True)
    if waveform is not None:
        write_truth(cases, branch)
        print(f"-> {TRUTH_FILE}\n[DONE]")


if __name__ == "__main__":
    main()
