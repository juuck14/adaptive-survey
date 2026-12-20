"""Paired inference for recorded survey-budget results, conditional on the bank and fitted policies."""
from __future__ import annotations

import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import t


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUDGETS = range(4, 10)
REPLICATES = range(1, 11)
METHODS = ("fixed", "bayesian", "non_graph", "graph")
GROUPS = (("mnl", "mean"), ("panel_mmnl", "mean"), ("panel_mmnl", "random_sd"))
MARGINS = (0.0, 2.5, 5.0, 10.0)
ALPHA = 0.05
SIGN_PATTERNS = np.array(list(product((-1, 1), repeat=len(REPLICATES))))


def load_round_mse():
    mse = {}
    for budget in BUDGETS:
        with (ROOT / f"budget_{budget:02}" / "per_run.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                gen, family = row["generator"], row["family"]
                key = (budget, gen, family, row["method"], int(row["replicate"]))
                if key in mse or int(row["n_parameters"]) != (5 if family == "random_sd" else 30):
                    raise ValueError(f"Duplicate or invalid result for {key}")
                error = float(row["rmse"])
                if not np.isfinite(error) or error < 0:
                    raise ValueError(f"Invalid RMSE for {key}")
                mse[key] = error**2
    expected = {(k, g, f, m, r) for k in BUDGETS for g, f in GROUPS for m in METHODS for r in REPLICATES}
    if set(mse) != expected:
        raise ValueError("Expected each budget, generator/parameter group, method and replicate exactly once")
    return {(k, g, f, m): np.array([mse[k, g, f, m, r] for r in REPLICATES])
            for k in BUDGETS for g, f in GROUPS for m in METHODS}


def holm(records, field, label):
    sorted_records = sorted(records, key=lambda row: row[field])
    running = 0.0
    for i, row in enumerate(sorted_records):
        running = max(running, (len(records) - i) * row[field])
        row[label] = min(1.0, running)


def contrast(d):
    location = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    if se == 0:
        raise ValueError("A selected contrast has zero sampling variance")
    return location, se, location / se


def rmse_change(x, y):
    return 100 * (np.sqrt(x.mean() / y.mean()) - 1)


def sign_flip(d):
    sums = np.abs(SIGN_PATTERNS @ d)
    tolerance = 32 * np.finfo(float).eps * np.abs(d).sum()
    return float(np.mean(sums >= abs(d.sum()) - tolerance))


def same_budget_tests(mse):
    critical = t.ppf(1 - ALPHA / 2, len(REPLICATES) - 1)
    rows = []
    for k in BUDGETS:
        for gen, family in GROUPS:
            for a, b in combinations(METHODS, 2):
                x, y = mse[k, gen, family, b], mse[k, gen, family, a]
                d = x - y
                loc, se, statistic = contrast(d)
                rows.append({"budget": k, "generator": gen, "family": family, "method_a": a, "method_b": b,
                             "rmse_a": float(np.sqrt(y.mean())), "rmse_b": float(np.sqrt(x.mean())),
                             "relative_rmse_b_minus_a_pct": float(rmse_change(x, y)), "mean_mse_b_minus_a": loc,
                             "mse_ci95_lower": loc - critical * se, "mse_ci95_upper": loc + critical * se,
                             "b_lower_rounds": int((d < 0).sum()), "n_rounds": len(d),
                             "p_paired_t": float(2 * t.sf(abs(statistic), len(d) - 1)),
                             "p_signflip": sign_flip(d)})
    for name in ("p_paired_t", "p_signflip"):
        holm(rows, name, f"{name}_holm_108")
    return rows


def margin_upper(x, y):
    """One-sided 95% upper bound for the pooled RMSE change via paired test inversion."""
    n = len(x)
    cutoff = t.ppf(1 - ALPHA, n - 1)
    if y.mean() <= cutoff * y.std(ddof=1) / np.sqrt(n):
        return float("inf")

    def upper(c):
        d = x - c * y
        return d.mean() + cutoff * d.std(ddof=1) / np.sqrt(n)

    lower = float(x.mean() / y.mean())
    hi = max(2 * lower, 1.0)
    while upper(hi) > 0:
        hi *= 2
    boundary = brentq(upper, lower, hi)
    return float(100 * (np.sqrt(boundary) - 1))


def noninferiority_tests(mse):
    endpoints, claims = [], []
    for k in range(4, 9):
        for method in METHODS[1:]:
            group_rows = {}
            for gen, family in GROUPS:
                x, y = mse[k, gen, family, method], mse[9, gen, family, "fixed"]
                upper = margin_upper(x, y)
                for margin in MARGINS:
                    delta = x - (1 + margin / 100)**2 * y
                    _, _, value = contrast(delta)
                    p_value = float(t.cdf(value, len(delta) - 1))
                    if (p_value < ALPHA) != (margin > upper):
                        raise RuntimeError("Non-inferiority t-test and upper bound disagree")
                    row = {"budget": k, "method": method, "generator": gen, "family": family,
                           "rmse_adaptive": float(np.sqrt(x.mean())), "rmse_fixed_9": float(np.sqrt(y.mean())),
                           "relative_rmse_change_pct": float(rmse_change(x, y)), "upper95_rmse_change_pct": upper,
                           "margin_pct": margin, "p_noninferiority": p_value, "n_rounds": len(delta)}
                    group_rows[gen, family, margin] = row
                    endpoints.append(row)
            for margin in MARGINS:
                for claim, groups in (("mnl_mean", GROUPS[:1]), ("panel_mmnl_joint", GROUPS[1:])):
                    values = [group_rows[g, f, margin] for g, f in groups]
                    claims.append({"budget": k, "method": method, "claim": claim, "margin_pct": margin,
                                   "max_endpoint_upper95_change_pct": max(item["upper95_rmse_change_pct"] for item in values),
                                   "p_noninferiority": max(item["p_noninferiority"] for item in values),
                                   "n_rounds": len(REPLICATES)})
    for margin in MARGINS:
        stated_margin = [row for row in claims if row["margin_pct"] == margin]
        holm(stated_margin, "p_noninferiority", "p_holm_30_at_margin")
    return endpoints, claims


def write_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    mse = load_round_mse()
    same = same_budget_tests(mse)
    endpoints, claims = noninferiority_tests(mse)
    assert (len(same), len(endpoints), len(claims)) == (108, 180, 120)
    write_csv("same_budget_tests.csv", same)
    write_csv("noninferiority_endpoints.csv", endpoints)
    write_csv("noninferiority_claims.csv", claims)


if __name__ == "__main__":
    main()
