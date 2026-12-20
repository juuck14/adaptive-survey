"""Summarize recovery with 4,096 Panel MMNL draws and unchanged MNL fits."""

import argparse
from collections import defaultdict
import csv
from itertools import product
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "four_method_seed2026_comparison_20261203"
BUDGETS = tuple(range(3, 10))
ROUNDS = tuple(range(1, 11))
METHODS = ("fixed", "bayesian", "non_graph", "graph")
TARGET = 9
GROUPS = {
    "mnl_mean": ("mnl", "mean", 30),
    "panel_mean": ("panel_mmnl", "mean", 30),
    "panel_sd": ("panel_mmnl", "random_sd", 5),
}
BY_SCENARIO = {(generator, family): endpoint for endpoint, (generator, family, _) in GROUPS.items()}
PANEL = ("panel_mean", "panel_sd")
COMPONENTS = {**{group: (group,) for group in GROUPS}, "panel_joint": PANEL}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def keyed(rows, key):
    result = {key(r): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Unexpected duplicate CSV keys")
    return result


def require_keys(mapping, expected, reservoir):
    expected = set(expected)
    if set(mapping) != expected:
        raise ValueError(f"Unexpected keys in {reservoir}. Missing {expected - set(mapping)}. Extra {set(mapping) - expected}.")


def check_close(actual, expected, detail):
    if not isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-13):
        raise ValueError(f"{detail}: {actual} differs from {expected}")


def curve_row(endpoint, method, budget, bias, pooled, bounds, draws):
    generator, family, n_parameters = GROUPS[endpoint]
    return dict(budget=budget, generator=generator, method=method, family=family,
                n_replicates=len(ROUNDS), n_parameters=n_parameters,
                mean_abs_coefficient_bias=bias, pooled_rmse=pooled, total_sd_bounds=bounds,
                sobol_draws=draws)


def curve_key(row):
    endpoint = BY_SCENARIO[row["generator"], row["family"]]
    return endpoint, row["method"], int(row["budget"])


def rms(values):
    return sqrt(fmean(v * v for v in values))


def compare(a, b):
    return 0 if isclose(a, b, rel_tol=0, abs_tol=1e-12) else (-1 if a < b else 1)


def read_previous(folder):
    curves = {}
    for row in read_csv(folder / "budget_curves.csv"):
        endpoint, method, budget = curve_key(row)
        key = endpoint, method, budget
        if key in curves or int(row["n_replicates"]) != len(ROUNDS) or int(row["n_parameters"]) != GROUPS[endpoint][2]:
            raise ValueError(f"Unexpected prior curve row for {key}")
        curves[key] = curve_row(endpoint, method, budget, float(row["mean_abs_coefficient_bias"]),
                                float(row["pooled_rmse"]), int(row["total_sd_bounds"]),
                                2048 if endpoint in PANEL else None)
    require_keys(curves, product(GROUPS, METHODS, BUDGETS), "previous curves")

    runs = defaultdict(dict)
    for row in read_csv(folder / "per_run_rmse.csv"):
        key = row["endpoint"], row["method"], int(row["budget"])
        rep = int(row["replicate"])
        value = float(row["rmse"])
        if rep in runs[key] or not isfinite(value) or value < 0:
            raise ValueError(f"Invalid prior run metric for {key}, repetition {rep}")
        runs[key][rep] = value
    require_keys(runs, curves, "previous run groups")
    for key, by_rep in runs.items():
        require_keys(by_rep, ROUNDS, f"previous runs for {key}")
        check_close(rms(by_rep.values()), curves[key]["pooled_rmse"], f"previous pooled RMSE for {key}")
    return curves, runs


def read_panel_budget(folder, budget, reference):
    estimated = defaultdict(dict)
    parameter_bounds = defaultdict(int)
    for row in read_csv(folder / "estimates.csv"):
        endpoint = BY_SCENARIO[row["generator"], row["family"]]
        method = row["method"]
        rep = int(row["replicate"])
        run_id = f"rep{rep:02}_panel_mmnl_{method}"
        if row["run_id"] != run_id:
            raise ValueError(f"Unexpected run identifier in {folder}: {row['run_id']}")
        key = endpoint, method, rep
        term = row["coefficient"]
        true_value, estimate, error = (float(row[col]) for col in ("reference", "estimate", "error"))
        if term in estimated[key] or not all(map(isfinite, (true_value, estimate, error))):
            raise ValueError(f"Invalid fit in {folder} for {key}, coefficient {term}")
        check_close(error, estimate - true_value, f"coefficient error for {key}, {term}")
        true_key = endpoint, term
        check_close(true_value, reference.setdefault(true_key, true_value), f"reference for {true_key}")
        estimated[key][term] = error
        is_bound = row["at_sd_bound"].lower()
        if is_bound not in ("true", "false"):
            raise ValueError(f"Invalid SD-bound flag for {key}, {term}")
        parameter_bounds[key] += int(is_bound == "true")
    require_keys(estimated, product(PANEL, METHODS, ROUNDS), f"estimates at K={budget}")

    overview = keyed(read_csv(folder / "overview.csv"),
                     lambda row: (BY_SCENARIO[row["generator"], row["family"]], row["method"]))
    per_run = keyed(read_csv(folder / "per_run.csv"),
                    lambda row: (BY_SCENARIO[row["generator"], row["family"]], row["method"], int(row["replicate"])))
    require_keys(overview, product(PANEL, METHODS), f"overview at K={budget}")
    require_keys(per_run, estimated, f"per-run records at K={budget}")
    curves = {}
    runs = {}
    for endpoint, method in product(PANEL, METHODS):
        n_terms = GROUPS[endpoint][2]
        terms = sorted(estimated[endpoint, method, ROUNDS[0]])
        all_reference_terms = {term for group, term in reference if group == endpoint}
        if len(terms) != n_terms or set(terms) != all_reference_terms:
            raise ValueError(f"Required {n_terms} common terms for {endpoint}, {method}, K={budget}")

        by_rep = {}
        sd_bounds = 0
        for rep in ROUNDS:
            key = endpoint, method, rep
            errs = estimated[key]
            run = per_run[key]
            require_keys(errs, terms, f"terms for {key}, K={budget}")
            value = rms(errs.values())
            check_close(value, float(run["rmse"]), f"repetition RMSE for {key}, K={budget}")
            if n_terms != int(run["n_parameters"]) or parameter_bounds[key] != int(run["sd_bounds"]):
                raise ValueError(f"Repetition sample size or SD bounds disagree for {key}, K={budget}")
            by_rep[rep] = value
            sd_bounds += parameter_bounds[key]

        bias = fmean(abs(fmean(estimated[endpoint, method, rep][term] for rep in ROUNDS)) for term in terms)
        rmse = rms(by_rep.values())
        summary = overview[endpoint, method]
        check_close(rmse, float(summary["pooled_rmse"]), f"pooled RMSE for {endpoint}, {method}, K={budget}")
        check_close(bias, float(summary["mean_abs_coefficient_bias"]), f"bias for {endpoint}, {method}, K={budget}")
        if (int(summary["n_replicates"]), int(summary["n_parameters"]), int(summary["total_sd_bounds"])) != (
                len(ROUNDS), n_terms, sd_bounds):
            raise ValueError(f"Unexpected overview counts for {endpoint}, {method}, K={budget}")
        key = endpoint, method, budget
        curves[key] = curve_row(endpoint, method, budget, bias, rmse, sd_bounds, 4096)
        runs[key] = by_rep
    return curves, runs


def panel_draw_comparison(previous, current, old_runs, new_runs):
    result = []
    for budget, endpoint, method in product(BUDGETS, PANEL, METHODS):
        key = endpoint, method, budget
        old, new = previous[key], current[key]
        rmse2048, rmse4096 = old["pooled_rmse"], new["pooled_rmse"]
        bias2048, bias4096 = old["mean_abs_coefficient_bias"], new["mean_abs_coefficient_bias"]
        comparisons = [compare(new_runs[key][rep], old_runs[key][rep]) for rep in ROUNDS]
        result.append(dict(budget=budget, endpoint=endpoint, method=method, n_replicates=len(ROUNDS),
                           n_parameters=new["n_parameters"], rmse_2048=rmse2048, rmse_4096=rmse4096,
                           rmse_delta_4096_minus_2048=rmse4096 - rmse2048,
                           rmse_relative_change_pct=100 * (rmse4096 / rmse2048 - 1) if rmse2048 else None,
                           mean_abs_bias_2048=bias2048, mean_abs_bias_4096=bias4096,
                           bias_delta_4096_minus_2048=bias4096 - bias2048,
                           paired_rounds_rmse_4096_lower=comparisons.count(-1),
                           paired_rounds_rmse_equal=comparisons.count(0),
                           total_sd_bounds_2048=old["total_sd_bounds"], total_sd_bounds_4096=new["total_sd_bounds"]))
    return result


def at_nine(curves, runs):
    result = []
    for endpoint, method in product(GROUPS, METHODS):
        fixed, current = (endpoint, "fixed", TARGET), (endpoint, method, TARGET)
        paired = [compare(runs[current][rep], runs[fixed][rep]) for rep in ROUNDS]
        rmse_fixed = curves[fixed]["pooled_rmse"]
        rmse = curves[current]["pooled_rmse"]
        result.append({**curves[current], "fixed9_pooled_rmse": rmse_fixed,
                       "rmse_delta_vs_fixed": rmse - rmse_fixed,
                       "rmse_reduction_vs_fixed_pct": 100 * (1 - rmse / rmse_fixed) if rmse_fixed else None,
                       "paired_rounds_lower_than_fixed": paired.count(-1),
                       "paired_rounds_equal_to_fixed": paired.count(0),
                       "paired_rounds_higher_than_fixed": paired.count(1)})
    return result


def first(budgets):
    return budgets[0] if budgets else None


def qualifying(runs, method, endpoints, reps):
    def score(endpoint, survey_method, budget):
        return rms(runs[endpoint, survey_method, budget][rep] for rep in reps)

    fixed9 = {part: score(part, "fixed", TARGET) for part in endpoints}
    return [k for k in BUDGETS if all(score(part, method, k) <= fixed9[part] for part in endpoints)]


def attainments(curves, runs, previous_folder, old_runs):
    pooled, per_run = [], []
    prior = keyed(read_csv(previous_folder / "minimum_pooled.csv"), lambda row: (row["endpoint"], row["method"]))
    require_keys(prior, product(COMPONENTS, METHODS[1:]), "previous attainment summary")
    for method, endpoint in product(METHODS[1:], COMPONENTS):
        parts = COMPONENTS[endpoint]
        passing = qualifying(runs, method, parts, ROUNDS)
        k_first = first(passing)
        one_rep = [qualifying(runs, method, parts, (rep,)) for rep in ROUNDS]
        loo = [first(qualifying(runs, method, parts, tuple(rep for rep in ROUNDS if rep != omitted)))
               for omitted in ROUNDS]
        loo_hits = [k for k in loo if k is not None]
        n_reached = sum(map(bool, one_rep))
        n_reached_at_9 = sum(TARGET in ks for ks in one_rep)
        old_passing = qualifying(old_runs, method, parts, ROUNDS)
        old_first = first(old_passing)
        old_n = sum(bool(qualifying(old_runs, method, parts, (rep,))) for rep in ROUNDS)
        old_record = prior[endpoint, method]
        if str(old_first or "") != old_record["minimum_budget"] or old_n != int(old_record["n_reached"]):
            raise ValueError(f"Prior attainment metrics disagree for {endpoint}, {method}")

        fixed9_mean = curves["panel_mean", "fixed", TARGET]["pooled_rmse"] if endpoint == "panel_joint" else None
        fixed9_sd = curves["panel_sd", "fixed", TARGET]["pooled_rmse"] if endpoint == "panel_joint" else None
        rmse_min_mean = curves["panel_mean", method, k_first]["pooled_rmse"] if endpoint == "panel_joint" and k_first else None
        rmse_min_sd = curves["panel_sd", method, k_first]["pooled_rmse"] if endpoint == "panel_joint" and k_first else None
        fixed9_rmse = curves[endpoint, "fixed", TARGET]["pooled_rmse"] if endpoint in GROUPS else None
        rmse_min = curves[endpoint, method, k_first]["pooled_rmse"] if endpoint in GROUPS and k_first else None
        pooled.append(dict(method=method, endpoint=endpoint, minimum_budget=k_first,
                           questions_saved=TARGET-k_first if k_first is not None else None,
                           n_reached=n_reached, n_rounds=len(ROUNDS), n_reached_at_9=n_reached_at_9,
                           loo_minimum=min(loo_hits, default=None), loo_maximum=max(loo_hits, default=None),
                           n_loo_attained=len(loo_hits), passing_budgets=";".join(map(str, passing)),
                           fixed9_rmse=fixed9_rmse, rmse_at_minimum=rmse_min,
                           joint_fixed9_mean_rmse=fixed9_mean, joint_mean_rmse_at_minimum=rmse_min_mean,
                           joint_fixed9_sd_rmse=fixed9_sd, joint_sd_rmse_at_minimum=rmse_min_sd,
                           prior_2048_minimum_budget=old_first, prior_2048_n_reached=old_n))
        for rep, ks in zip(ROUNDS, one_rep, strict=True):
            k = first(ks)
            per_run.append(dict(method=method, endpoint=endpoint, replicate=rep, minimum_budget=k,
                                questions_saved=TARGET-k if k is not None else None,
                                passing_budgets=";".join(map(str, ks)), meets_at_9=TARGET in ks))
    return pooled, per_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    parser.add_argument("--destination", type=Path, default=HERE)
    args = parser.parse_args()

    previous, old_runs = read_previous(args.previous)
    curves = {key: row for key, row in previous.items() if key[0] == "mnl_mean"}
    runs = {key: row for key, row in old_runs.items() if key[0] == "mnl_mean"}
    reference = {}
    for budget in BUDGETS:
        panel, panel_runs = read_panel_budget(args.source / f"budget_{budget:02}", budget, reference)
        curves.update(panel)
        runs.update(panel_runs)
    comparison = at_nine(curves, runs)
    integration = panel_draw_comparison(previous, curves, old_runs, runs)
    pooled, per_run = attainments(curves, runs, args.previous, old_runs)
    ordered_keys = list(product(GROUPS, METHODS, BUDGETS))
    run_rows = [dict(endpoint=endpoint, method=method, budget=budget, replicate=rep,
                     rmse=runs[endpoint, method, budget][rep])
                for endpoint, method, budget in ordered_keys for rep in ROUNDS]

    args.destination.mkdir(parents=True, exist_ok=True)
    for stem, rows in (
        ("budget_curves", [curves[key] for key in ordered_keys]),
        ("comparison_9_questions", comparison),
        ("panel_mmnl_draw_sensitivity", integration),
        ("minimum_pooled", pooled),
        ("minimum_per_run", per_run),
        ("per_run_rmse", run_rows),
    ):
        write_csv(args.destination / f"{stem}.csv", rows)
    print(f"Verified {len(run_rows)} method-budget-family-repetition entries and wrote six summaries.")


if __name__ == "__main__":
    main()
