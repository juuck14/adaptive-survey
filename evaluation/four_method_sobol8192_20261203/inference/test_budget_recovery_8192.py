"""Repeat the paired question-budget inference on the verified 8,192-draw results."""

import csv
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "per_run_rmse.csv"
LEGACY = HERE.parents[1] / "four_method_question_budget_20261125" / "inference"
sys.path.insert(0, str(LEGACY))
import test_budget_recovery as paired


ENDPOINTS = {
    "mnl_mean": ("mnl", "mean"),
    "panel_mean": ("panel_mmnl", "mean"),
    "panel_sd": ("panel_mmnl", "random_sd"),
}


def load_round_mse():
    errors = {}
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            k, rep, method = int(row["budget"]), int(row["replicate"]), row["method"]
            rmse = float(row["rmse"])
            key = (k, *ENDPOINTS[row["endpoint"]], method, rep)
            if key in errors or rmse < 0 or not math.isfinite(rmse):
                raise ValueError(f"Invalid per-round error for {key}")
            errors[key] = rmse**2

    expected = {(k, gen, family, method, rep)
                for k in range(3, 10) for gen, family in paired.GROUPS
                for method in paired.METHODS for rep in paired.REPLICATES}
    if set(errors) != expected:
        raise ValueError("Incomplete paired results")
    if any(errors[3, gen, fam, method, rep] != errors[3, gen, fam, "fixed", rep]
           for gen, fam in paired.GROUPS for method in paired.METHODS for rep in paired.REPLICATES):
        raise ValueError("The shared three-question results differ")
    return {(k, gen, family, method): np.array([errors[k, gen, family, method, rep] for rep in paired.REPLICATES])
            for k in paired.BUDGETS for gen, family in paired.GROUPS for method in paired.METHODS}


def main():
    mse = load_round_mse()
    same = paired.same_budget_tests(mse)
    endpoints, claims = paired.noninferiority_tests(mse)
    # The separate panel endpoints are descriptive follow-up hypotheses.
    for margin in paired.MARGINS:
        panel = [row for row in endpoints if row["margin_pct"] == margin and row["generator"] == "panel_mmnl"]
        paired.holm(panel, "p_noninferiority", "p_holm_30_panel_endpoints_at_margin")
    assert (len(same), len(endpoints), len(claims)) == (108, 180, 120)
    # DictWriter expects a consistent field list, including for the MNL rows.
    for row in endpoints:
        row.setdefault("p_holm_30_panel_endpoints_at_margin", "")
    paired.HERE = HERE
    paired.write_csv("same_budget_tests.csv", same)
    paired.write_csv("noninferiority_endpoints.csv", endpoints)
    paired.write_csv("noninferiority_claims.csv", claims)


if __name__ == "__main__":
    main()
