"""Audit and summarize the aligned four-method survey comparison."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent
sys.path.insert(0, str(OUTPUT / "fixed_bayesian_question_budget_20261202"))
import summarize_comparison as shared

BUDGETS, ROUNDS, GROUPS, ENDPOINTS = shared.BUDGETS, shared.ROUNDS, shared.GROUPS, shared.ENDPOINTS
METHODS = ("fixed", "bayesian", "non_graph", "graph")
NEW_NINE = OUTPUT / "non_graph_seed2026_recovery_20261203"
PREVIOUS_NINE = OUTPUT / "non_graph_parameter_recovery_20261202"
FIXED = OUTPUT / "question_budget_recovery_20261124"
BAYESIAN = OUTPUT / "fixed_bayesian_question_budget_20261202"
GRAPH = OUTPUT / "four_method_question_budget_20261125"
ARCHIVE_NINE = {
    "fixed": OUTPUT / "parameter_recovery_three_methods_20261124",
    "bayesian": OUTPUT / "bayesian_parameter_recovery_20261202",
    "non_graph": NEW_NINE,
    "graph": OUTPUT / "graph_code_review_20261124",
}


def read_fit(folder, rep, scenario, method, budget=9):
    run_id = f"rep{rep:02}_{scenario}_{method}"
    file = folder / "fits" / f"{run_id}.json"
    result = json.loads(file.read_text(encoding="utf-8"))
    settings = result["inputs"]
    stage = result["stages"][-1]
    if (result["run_id"] != run_id or result["mean_rank"] != 30 or result["respondents"] != 1500
            or result["tasks"] != budget * 1500 or settings.get("question_budget", 9) != budget
            or settings["draw_power"] != 11 or "CONVERGENCE" not in stage["status"]
            or (scenario == "panel_mmnl" and stage["draws"] != 2048)):
        raise ValueError(f"Incompatible estimate in {file}")
    return result


def checked_frame(result, source_hash, fixed9):
    keys = ("catalog_sha256", "reference_sha256", "draw_power")
    settings = result["inputs"]
    truth = shared.frame(fixed9)
    outcome = shared.frame(result)
    if (result["cohort_sha256"] != fixed9["cohort_sha256"] or settings["source_sha256"] != source_hash
            or any(settings[key] != fixed9["inputs"][key] for key in keys) or outcome.keys() != truth.keys()
            or any(values[0] != truth[key][0] or not math.isfinite(values[1]) for key, values in outcome.items())):
        raise ValueError(f"Cohort, schema, or source mismatch for {result['run_id']}")
    return outcome


def filename(folder, rep, scenario, method):
    return folder / f"responses_rep{rep:02}_{scenario}_{method}.csv"


def collect(project):
    folders = {
        "fixed": project / "adaptive_survey_submission_20261120/responses",
        "bayesian": project / "Bayesian_Adaptive_Design_New/Bayesian_Adaptive_Design/survey_results",
        "non_graph": project / "adaptive_survey_submission_seed2026_20261202/responses",
        "graph": project / "GNNcode/code/outputs/gnn2-slide-n1200-v300-n500-rep10-single-20261124/surveys",
    }
    old_responses = project / "adaptive_survey_submission_harmonized_20261202/responses"
    budget_dirs = {"fixed": FIXED, "bayesian": BAYESIAN, "non_graph": HERE, "graph": GRAPH}
    errors, sd_bounds, old_errors = {}, {}, {}
    gradients = []
    for scenario in ("mnl", "panel_mmnl"):
        for rep in ROUNDS:
            paths = {method: filename(folders[method], rep, scenario, method) for method in METHODS}
            sources = {method: hashlib.sha256(path.read_bytes()).hexdigest() for method, path in paths.items()}
            initial = shared.first_three(paths["fixed"])
            if len(initial) != 4500 or any(initial != shared.first_three(p) for p in paths.values()):
                raise ValueError(f"Nonmatching initial tasks for {scenario} replicate {rep}")
            anchor = read_fit(ARCHIVE_NINE["fixed"], rep, scenario, "fixed")

            old_source = filename(old_responses, rep, scenario, "non_graph")
            old_hash = hashlib.sha256(old_source.read_bytes()).hexdigest()
            previous = checked_frame(read_fit(PREVIOUS_NINE, rep, scenario, "non_graph"), old_hash, anchor)
            for endpoint, (gen, family) in GROUPS.items():
                if gen == scenario:
                    old_errors.setdefault(endpoint, {})[rep] = [
                        val - ref for (fam, _), (ref, val, _) in sorted(previous.items()) if fam == family
                    ]
            new_fixed = read_fit(NEW_NINE, rep, scenario, "fixed")
            new_fixed_path = filename(folders["non_graph"], rep, scenario, "fixed")
            new_fixed_hash = hashlib.sha256(new_fixed_path.read_bytes()).hexdigest()
            if checked_frame(new_fixed, new_fixed_hash, anchor) != shared.frame(anchor):
                raise ValueError("Refitted Fixed estimates differ from archived estimates")

            for budget in BUDGETS:
                for method in METHODS:
                    # One matched fit is sufficient for the common 3-question prefix.
                    used = "fixed" if budget == 3 else method
                    base = ARCHIVE_NINE[used] if budget == 9 else budget_dirs[used] / f"budget_{budget:02}"
                    fit = read_fit(base, rep, scenario, used, budget)
                    actual = checked_frame(fit, sources[used], anchor)
                    gradients.append(fit["stages"][-1]["projected_score_max"])
                    for endpoint, (gen, family) in GROUPS.items():
                        if gen == scenario:
                            key = (endpoint, method, budget)
                            records = [values for (fam, _), values in sorted(actual.items()) if fam == family]
                            errors.setdefault(key, {})[rep] = [est - ref for ref, est, _ in records]
                            sd_bounds.setdefault(key, {})[rep] = sum(bound for _, _, bound in records)
    return errors, sd_bounds, old_errors, max(gradients)


def minimum(errors, components, method, rounds):
    thresholds = {group: shared.rmse(errors[group, "fixed", 9], rounds) for group in components}
    return next((k for k in BUDGETS if all(shared.rmse(errors[group, method, k], rounds) <= thresholds[group]
                                           for group in components)), None)


def attainments(errors):
    pooled, per_run = [], []
    for method in METHODS[1:]:
        for endpoint, components in ENDPOINTS.items():
            value = minimum(errors, components, method, ROUNDS)
            run_values = [minimum(errors, components, method, (rep,)) for rep in ROUNDS]
            loo = [minimum(errors, components, method, tuple(r for r in ROUNDS if r != rep)) for rep in ROUNDS]
            loo_hits = [k for k in loo if k is not None]
            pooled.append(dict(method=method, endpoint=endpoint, minimum_budget=value,
                               questions_saved=None if value is None else 9-value,
                               n_reached=sum(k is not None for k in run_values), n_rounds=len(ROUNDS),
                               loo_minimum=min(loo_hits, default=None), loo_maximum=max(loo_hits, default=None),
                               n_loo_attained=len(loo_hits)))
            per_run.extend(dict(method=method, endpoint=endpoint, replicate=rep, minimum_budget=k,
                                questions_saved=None if k is None else 9-k)
                           for rep, k in zip(ROUNDS, run_values, strict=True))
    return pooled, per_run


def seed_comparison(errors, previous):
    from statistics import fmean
    comparisons = []
    for endpoint, old in previous.items():
        new = errors[endpoint, "non_graph", 9]
        before, after = shared.rmse(old, ROUNDS), shared.rmse(new, ROUNDS)
        old_bias = fmean(abs(fmean(values)) for values in zip(*[old[r] for r in ROUNDS], strict=True))
        new_bias = fmean(abs(fmean(values)) for values in zip(*[new[r] for r in ROUNDS], strict=True))
        comparisons.append(dict(endpoint=endpoint, old_seed=20261118, new_seed=2026, n_replicates=len(ROUNDS),
                                bias_old=old_bias, bias_new=new_bias, rmse_old=before, rmse_new=after,
                                rmse_change_pct=100*(after/before-1),
                                paired_rounds_new_lower=sum(shared.rmse(new, (r,)) < shared.rmse(old, (r,))
                                                            for r in ROUNDS)))
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    errors, sd_bounds, previous, max_score = collect(args.project)
    curves = shared.curve_table(errors, sd_bounds)
    pooled, per_run = attainments(errors)
    shared.HERE = HERE
    shared.write_csv("budget_curves", curves)
    shared.write_csv("comparison_9_questions", [row for row in curves if row["budget"] == 9])
    shared.write_csv("non_graph_seed_comparison", seed_comparison(errors, previous))
    shared.write_csv("minimum_pooled", pooled)
    shared.write_csv("minimum_per_run", per_run)
    shared.write_csv("per_run_rmse", [
        dict(endpoint=endpoint, method=method, budget=budget, replicate=rep, rmse=shared.rmse(values, (rep,)))
        for (endpoint, method, budget), values in sorted(errors.items()) for rep in ROUNDS
    ])
    print(f"Verified 560 method-by-budget-by-generator fits across 10 paired replications; "
          f"maximum projected score {max_score:.4g}.")


if __name__ == "__main__":
    main()
