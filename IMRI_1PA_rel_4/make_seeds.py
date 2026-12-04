"""results/seeds.json: the LM start of every point, the injection with all four coefficients at 0 (user, 2026-11-30).

    {point: {name: value for name in config.FIT_PARAMS}}

chi2 starts at its injected value too; the start is plain 1PA at the injection. CPU only; run once on the login node:
    python make_seeds.py
"""
import json

import config as C


def seed(point):
    """The injection in config.FIT_PARAMS order (coefficients 0 through config.DEV_INJ)."""
    row = C.signal_row(point)
    return {n: C.injected_value(row, n) for n in C.FIT_PARAMS}


def main():
    seeds = {p: seed(p) for p in C.POINTS}
    C.OUT_ROOT.mkdir(exist_ok=True)
    C.SEEDS_FILE.write_text(json.dumps(seeds, indent=1))
    print(f"wrote {C.SEEDS_FILE}: {len(seeds)} points, coefficients "
          + ", ".join(f"{n}={seeds['0'][n]}" for n in C.DEV_SLOTS))


if __name__ == "__main__":
    main()
