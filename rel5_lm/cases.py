"""Fit cases for the Fisher, summary and plots.

A case is a set of LM arms (config.CASES, e.g. "free" = ("full", "ladder")); each point uses the highest-overlap
fit among its case's arms. "combined" (EMRI) has no arms of its own: the prior_1 fit at config.COMBINED_PRIOR, the
free fit everywhere else. The case of a run comes from the environment, REL5_CASE (default "free").
"""
import os

import config as C

CASE = os.environ.get("REL5_CASE", "free")
COMBINED_PRIOR = tuple(getattr(C, "COMBINED_PRIOR", ()))
COMBINED_ARM_CASE = getattr(C, "COMBINED_ARM_CASE", "prior_1")    # the prior case "combined" takes its 9 fits from


def all_cases():
    return tuple(C.CASES) + (("combined",) if COMBINED_PRIOR else ())


def fisher_case(case, point):
    """The arm case whose fit and Fisher a point uses."""
    if case == "combined":
        return COMBINED_ARM_CASE if point in COMBINED_PRIOR else "free"
    return case


def case_note(case):
    if case == "combined":
        return f"{COMBINED_ARM_CASE} at idx" + ", ".join(COMBINED_PRIOR) + "; free elsewhere"
    return "arms " + ", ".join(C.CASES[case])


def case_suffix(case):
    return "" if case == "free" else f"_{case}"


def fisher_dir(case):
    return C.OUT_ROOT / f"fisher_at_best{case_suffix(case)}"


def fisher_path(point, case=CASE):
    return fisher_dir(fisher_case(case, point)) / f"fisher_{C.point_label(point)}.json"
