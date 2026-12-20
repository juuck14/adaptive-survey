"""Check matched prefixes and measure when Bayesian recovery reaches Fixed at K=9."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent
BUDGETS = range(3, 10)
ROUNDS = tuple(range(1, 11))
GROUPS = {
    "mnl_mean": ("mnl", "mean"),
    "panel_mean": ("panel_mmnl", "mean"),
    "panel_sd": ("panel_mmnl", "random_sd"),
}
ENDPOINTS = {
    **{name: (name,) for name in GROUPS},
    "panel_joint": ("panel_mean", "panel_sd"),
}


def write_csv(name, rows):
    with (HERE / f"{name}.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def first_three(path):
    fields = ("uuid", "context", "task_id", "chosen_alternative")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {tuple(row[key] for key in fields) + (int(row["question_order"]),)
                for row in csv.DictReader(stream) if int(row["question_order"]) <= 3}


def source_file(folder, replicate, generator, method):
    return folder / f"responses_rep{replicate:02}_{generator}_{method}.csv"


def load_fit(budget, replicate, generator, method):
    if method == "fixed":
        root = OUTPUT / "parameter_recovery_three_methods_20261124" if budget == 9 else (
            OUTPUT / "question_budget_recovery_20261124" / f"budget_{budget:02}"
        )
    else:
        root = OUTPUT / "bayesian_parameter_recovery_20261202" if budget == 9 else HERE / f"budget_{budget:02}"
    path = root / "fits" / f"rep{replicate:02}_{generator}_{method}.json"
    fit = json.loads(path.read_text(encoding="utf-8"))
    inputs = fit["inputs"]
    if ((fit["respondents"], fit["tasks"], fit["mean_rank"]) != (1500, budget * 1500, 30)
            or inputs.get("question_budget", 9) != budget
            or inputs["draw_power"] != 11
            or "CONVERGENCE" not in fit["stages"][-1]["status"]):
        raise ValueError(f"Unexpected sample, draw setting, or optimizer status in {path}")
    return fit


def frame(fit):
    return {(p["family"], p["coefficient"]): (p["reference"], p["estimate"], p["at_sd_bound"])
            for p in fit["coefficient_results"]}


def collect(args):
    errors = {}
    sd_bounds = {}
    for generator in ("mnl", "panel_mmnl"):
        for rep in ROUNDS:
            paths = {
                "fixed": source_file(args.fixed_responses, rep, generator, "fixed"),
                "bayesian": source_file(args.bayesian_responses, rep, generator, "bayesian"),
            }
            source_hashes = {method: hashlib.sha256(path.read_bytes()).hexdigest()
                             for method, path in paths.items()}
            first = first_three(paths["fixed"])
            if len(first) != 4500 or first != first_three(paths["bayesian"]):
                raise ValueError(f"Initial task/choice mismatch, {generator} replicate {rep}")
            anchor = load_fit(9, rep, generator, "fixed")
            anchor_frame = frame(anchor)
            for budget in BUDGETS:
                for method in ("fixed", "bayesian"):
                    # The exactly shared initial tasks and choices give the same K=3 likelihood.
                    stored_method = "fixed" if budget == 3 else method
                    fit = load_fit(budget, rep, generator, stored_method)
                    fitted_frame = frame(fit)
                    if (fit["cohort_sha256"] != anchor["cohort_sha256"]
                            or fit["inputs"]["catalog_sha256"] != anchor["inputs"]["catalog_sha256"]
                            or fit["inputs"]["reference_sha256"] != anchor["inputs"]["reference_sha256"]
                            or fit["inputs"]["source_sha256"] != source_hashes[stored_method]
                            or set(fitted_frame) != set(anchor_frame)
                            or any(v[0] != anchor_frame[k][0] for k, v in fitted_frame.items())):
                        raise ValueError(f"Unmatched evaluation provenance in {fit['run_id']} at K={budget}")
                    for endpoint, (scenario, family) in GROUPS.items():
                        if scenario == generator:
                            records = [(ref, est, bound) for (fam, _), (ref, est, bound) in sorted(fitted_frame.items())
                                       if fam == family]
                            key = (endpoint, method, budget)
                            errors.setdefault(key, {})[rep] = [est - ref for ref, est, _ in records]
                            sd_bounds.setdefault(key, {})[rep] = sum(bound for _, _, bound in records)
    return errors, sd_bounds


def rmse(group, rounds):
    return math.sqrt(fmean(error**2 for rep in rounds for error in group[rep]))


def curve_table(errors, sd_bounds):
    rows = []
    for (endpoint, method, budget), group in sorted(errors.items()):
        generator, family = GROUPS[endpoint]
        columns = list(zip(*(group[r] for r in ROUNDS)))
        rows.append(dict(budget=budget, generator=generator, method=method, family=family,
                         n_replicates=len(group), n_parameters=len(columns),
                         mean_abs_coefficient_bias=fmean(abs(fmean(column)) for column in columns),
                         pooled_rmse=rmse(group, ROUNDS),
                         total_sd_bounds=sum(sd_bounds[endpoint, method, budget].values())))
    return rows


def endpoint_minimum(errors, components, rounds):
    targets = {group: rmse(errors[group, "fixed", 9], rounds) for group in components}
    return next((k for k in BUDGETS if all(rmse(errors[group, "bayesian", k], rounds) <= targets[group]
                                           for group in components)), None)


def attainment_tables(errors):
    pooled, per_run = [], []
    for endpoint, components in ENDPOINTS.items():
        minimum = endpoint_minimum(errors, components, ROUNDS)
        rounds_reached = []
        for rep in ROUNDS:
            per_run_min = endpoint_minimum(errors, components, (rep,))
            per_run.append(dict(endpoint=endpoint, replicate=rep, minimum_budget=per_run_min,
                                questions_saved=9 - per_run_min if per_run_min is not None else None))
            if per_run_min is not None:
                rounds_reached.append(per_run_min)
        loo = [endpoint_minimum(errors, components, tuple(r for r in ROUNDS if r != omitted))
               for omitted in ROUNDS]
        loo_reached = [k for k in loo if k is not None]
        pooled.append(dict(endpoint=endpoint, minimum_budget=minimum,
                           questions_saved=9 - minimum if minimum is not None else None,
                           n_reached=len(rounds_reached), n_rounds=len(ROUNDS),
                           mean_budget_among_rounds_reaching=fmean(rounds_reached) if rounds_reached else None,
                           loo_minimum=min(loo_reached, default=None),
                           loo_maximum=max(loo_reached, default=None),
                           n_loo_attained=len(loo_reached)))
    return pooled, per_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed_responses", type=Path)
    parser.add_argument("bayesian_responses", type=Path)
    args = parser.parse_args()
    errors, sd_bounds = collect(args)
    write_csv("budget_curves", curve_table(errors, sd_bounds))
    pooled, per_run = attainment_tables(errors)
    write_csv("minimum_pooled", pooled)
    write_csv("minimum_per_run", per_run)


if __name__ == "__main__":
    main()
