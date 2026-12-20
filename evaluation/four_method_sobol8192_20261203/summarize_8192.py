"""Verify and summarize four-method recovery at 8,192 panel MMNL draws."""

import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import fmean
import sys


HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent
PREVIOUS = OUTPUT / "four_method_sobol4096_20261203"
TARGETED_START = OUTPUT / "four_method_seed2026_comparison_20261203" / "sensitivity_4096"
TARGETED_FITS = OUTPUT / "non_graph_sobol8192_scramble_20261203"
sys.path.insert(0, str(PREVIOUS))
import summarize_4096 as shared


BUDGETS, ROUNDS, METHODS = shared.BUDGETS, shared.ROUNDS, shared.METHODS
GROUPS, PANEL = shared.GROUPS, shared.PANEL
DRAWS, DRAW_SEED = 8192, 20261203
# SHA-256 of the float64 array of transformed Sobol draws followed by their negatives.
DRAW_HASH = "061b0f442499ad3294b0122a7b245cf75096f0af2382df17fd40dddb58c33070"
REUSED = {("fixed", 9), ("non_graph", 8)}
PROFILE = ("sample_id", "uuid", "context", "GEN_Z", "GEND_F", "GEND_O", "GEND_PNO",
           "EDU_1", "EDU_2", "EDU_3", "EDU_5", "EDU_6")


def source_dirs(project):
    return {
        "fixed": project / "adaptive_survey_submission_20261120/responses",
        "bayesian": project / "Bayesian_Adaptive_Design_New/Bayesian_Adaptive_Design/survey_results",
        "non_graph": project / "adaptive_survey_submission_seed2026_20261202/responses",
        "graph": project / "GNNcode/code/outputs/gnn2-slide-n1200-v300-n500-rep10-single-20261124/surveys",
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def response_path(folders, method, rep):
    return folders[method] / f"responses_rep{rep:02}_panel_mmnl_{method}.csv"


def initial_rows(path):
    fields = (*PROFILE, "task_id", "chosen_alternative")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {tuple(row[key] for key in fields) + (int(row["question_order"]),)
                for row in csv.DictReader(stream) if int(row["question_order"]) <= 3}


def check_shared_inputs(folders):
    source_hashes = {}
    for rep in ROUNDS:
        paths = {method: response_path(folders, method, rep) for method in METHODS}
        anchor = initial_rows(paths["fixed"])
        if len(anchor) != 4500 or len({row[1] for row in anchor}) != 1500:
            raise ValueError(f"Invalid shared prefix in replicate {rep}")
        for method, path in paths.items():
            if method != "fixed" and initial_rows(path) != anchor:
                raise ValueError(f"Nonmatching first three questions or responses for {method}, replicate {rep}")
            source_hashes[method, rep] = digest(path)

        duplicate = folders["non_graph"] / paths["fixed"].name
        models = (*PROFILE, "question_order", "task_id", "chosen_alternative")
        fixed_rows, copied_rows = (sorted(tuple(row[key] for key in models) for row in shared.read_csv(path))
                                   for path in (paths["fixed"], duplicate))
        if fixed_rows != copied_rows or len(copied_rows) != 13500:
            raise ValueError(f"Fixed response export differs in modeling fields in replicate {rep}")
        source_hashes["fixed_copy", rep] = digest(duplicate)
    return source_hashes


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fit_record(fit):
    return {(entry["family"], entry["coefficient"]): entry for entry in fit["coefficient_results"]}


def check_budget_fits(folder, budget, report_methods, previous, source_hashes, cohorts):
    prior_folder = previous / folder.name
    methods = ("fixed",) if budget == BUDGETS[0] else report_methods
    expected_files = {f"rep{rep:02}_panel_mmnl_{method}.json" for method, rep in product(methods, ROUNDS)
                      if (method, budget) not in REUSED}
    fits = {path.name: path for path in (folder / "fits").glob("*.json")}
    shared.require_keys(fits, expected_files, folder / "fits")
    truth_hash = digest(OUTPUT / "Response_Generator_Handoff/models/mmnl.json")
    catalog_hash = digest(OUTPUT / "survey_team_handoff_20261112/task_catalog.csv")
    records = {}
    max_score = 0.0
    for method, rep in product(methods, ROUNDS):
        run_id = f"rep{rep:02}_panel_mmnl_{method}"
        reused = (method, budget) in REUSED
        path = ((TARGETED_FITS / folder.name / "fits" / f"{run_id}.json") if reused
                else fits[f"{run_id}.json"])
        result = read_json(path)
        settings = result["inputs"]
        stage = result["stages"][-1]
        warm = (TARGETED_START / folder.name if reused else prior_folder) / "fits" / path.name
        warm_result = read_json(warm)
        raw_method = "fixed_copy" if reused and method == "fixed" else method
        expected = dict(source_sha256=source_hashes[raw_method, rep], reference_sha256=truth_hash,
                        catalog_sha256=catalog_hash, question_budget=budget, draw_power=13,
                        base_scramble_seed=DRAW_SEED, sobol_base_points=4096, antithetic_draws=True,
                        draw_sha256=DRAW_HASH, warm_start_sha256=digest(warm))
        snapshot = (result["run_id"], result["replicate"], result["generator"], result["method"],
                    result["respondents"], result["tasks"], result["mean_rank"])
        if (snapshot != (run_id, rep, "panel_mmnl", method, 1500, 1500 * budget, 30)
                or any(settings.get(key) != value for key, value in expected.items())
                or warm_result["inputs"]["source_sha256"] != expected["source_sha256"]
                or warm_result["stages"][-1]["draws"] != 4096
                or stage["draws"] != DRAWS or "CONVERGENCE" not in stage["status"]
                or not isfinite(stage["loss_per_task"]) or not isfinite(stage["projected_score_max"])):
            raise ValueError(f"Incompatible source, draw, fit or convergence metadata in {path}")
        cohort = result["cohort_sha256"]
        if cohort != cohorts.setdefault(rep, cohort) or cohort != warm_result["cohort_sha256"]:
            raise ValueError(f"Cohort mismatch in {path}")
        current, prior = fit_record(result), fit_record(warm_result)
        shared.require_keys(current, prior, path)
        if len(current) != 35 or len(result["coefficient_results"]) != 35:
            raise ValueError(f"Invalid parameter count in {path}")
        for term, entry in current.items():
            if entry["reference"] != prior[term]["reference"]:
                raise ValueError(f"Reference changed for {term} in {path}")
            shared.check_close(entry["error"], entry["estimate"] - entry["reference"], f"{term} in {path}")
        for shared_method in (report_methods if budget == BUDGETS[0] else (method,)):
            for term, entry in current.items():
                records[shared_method, rep, *term] = entry
        max_score = max(max_score, float(stage["projected_score_max"]))

    def key(row):
        return row["method"], int(row["replicate"]), row["family"], row["coefficient"]

    csv_records = shared.keyed(shared.read_csv(folder / "estimates.csv"), key)
    shared.require_keys(csv_records, records, folder / "estimates.csv")
    for term, expected in records.items():
        actual = csv_records[term]
        for field in ("reference", "estimate", "error"):
            shared.check_close(float(actual[field]), expected[field], f"{term}, {field}, K={budget}")
        if actual["at_sd_bound"].lower() != str(expected["at_sd_bound"]).lower():
            raise ValueError(f"SD bound differs for {term}, K={budget}")
    return records, len(methods) * len(ROUNDS), max_score


def panel_metrics(folder, budget, methods, records):
    estimates = defaultdict(dict)
    for (method, rep, family, term), row in records.items():
        endpoint = shared.BY_SCENARIO["panel_mmnl", family]
        estimates[endpoint, method, rep][term] = row
    overview = shared.keyed(shared.read_csv(folder / "overview.csv"),
                            lambda row: (shared.BY_SCENARIO[row["generator"], row["family"]], row["method"]))
    per_run = shared.keyed(shared.read_csv(folder / "per_run.csv"), lambda row: (
        shared.BY_SCENARIO[row["generator"], row["family"]], row["method"], int(row["replicate"])))
    shared.require_keys(overview, product(PANEL, methods), f"overview at K={budget}")
    shared.require_keys(per_run, product(PANEL, methods, ROUNDS), f"per-run metrics at K={budget}")
    curves, runs = {}, {}
    for endpoint, method in product(PANEL, methods):
        n_terms = GROUPS[endpoint][2]
        coefficient_terms = estimates[endpoint, method, ROUNDS[0]]
        if len(coefficient_terms) != n_terms:
            raise ValueError(f"Wrong parameter count for {endpoint}, {method}, K={budget}")
        by_rep = {}
        bounds = 0
        for rep in ROUNDS:
            fit = estimates[endpoint, method, rep]
            detail = f"{endpoint}, {method}, K={budget}, replicate {rep}"
            shared.require_keys(fit, coefficient_terms, detail)
            rmse = shared.rms(row["error"] for row in fit.values())
            rep_bounds = sum(row["at_sd_bound"] for row in fit.values())
            actual = per_run[endpoint, method, rep]
            shared.check_close(float(actual["rmse"]), rmse, detail)
            if (int(actual["n_parameters"]), int(actual["sd_bounds"])) != (n_terms, rep_bounds):
                raise ValueError(f"Wrong summary counts for {detail}")
            by_rep[rep] = rmse
            bounds += rep_bounds

        bias = fmean(abs(fmean(estimates[endpoint, method, rep][term]["error"] for rep in ROUNDS))
                     for term in coefficient_terms)
        rmse = shared.rms(by_rep.values())
        actual = overview[endpoint, method]
        detail = f"{endpoint}, {method}, K={budget}"
        shared.check_close(float(actual["pooled_rmse"]), rmse, detail)
        shared.check_close(float(actual["mean_abs_coefficient_bias"]), bias, detail)
        counts = tuple(int(actual[key]) for key in ("n_replicates", "n_parameters", "total_sd_bounds"))
        if counts != (len(ROUNDS), n_terms, bounds):
            raise ValueError(f"Wrong overview counts for {detail}")
        key = endpoint, method, budget
        curves[key] = shared.curve_row(endpoint, method, budget, bias, rmse, bounds, DRAWS)
        runs[key] = by_rep
    return curves, runs


def compare_draws(previous, current, old_runs, new_runs):
    rows = []
    for budget, endpoint, method in product(BUDGETS, PANEL, METHODS):
        key = endpoint, method, budget
        if key not in current:
            continue
        before, after = previous[key], current[key]
        rmse_before, rmse_after = before["pooled_rmse"], after["pooled_rmse"]
        bias_before, bias_after = before["mean_abs_coefficient_bias"], after["mean_abs_coefficient_bias"]
        paired = [shared.compare(new_runs[key][rep], old_runs[key][rep]) for rep in ROUNDS]
        rows.append(dict(budget=budget, endpoint=endpoint, method=method, n_replicates=len(ROUNDS),
                         n_parameters=after["n_parameters"], rmse_4096=rmse_before, rmse_8192=rmse_after,
                         rmse_delta_8192_minus_4096=rmse_after - rmse_before,
                         rmse_relative_change_pct=100 * (rmse_after / rmse_before - 1) if rmse_before else None,
                         mean_abs_bias_4096=bias_before, mean_abs_bias_8192=bias_after,
                         bias_delta_8192_minus_4096=bias_after - bias_before,
                         paired_rounds_rmse_8192_lower=paired.count(-1),
                         paired_rounds_rmse_equal=paired.count(0),
                         total_sd_bounds_4096=before["total_sd_bounds"], total_sd_bounds_8192=after["total_sd_bounds"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--adaptive-prefixes-only", action="store_true",
                        help="Require only adaptive panel MMNL fits at K=4 through K=8.")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    previous, old_runs = shared.read_previous(PREVIOUS)
    for row in shared.read_csv(PREVIOUS / "budget_curves.csv"):
        endpoint, method, budget = shared.curve_key(row)
        if row["sobol_draws"] != ("4096" if endpoint in PANEL else ""):
            raise ValueError(f"Unexpected baseline draw count for {endpoint}, {method}, K={budget}")
    curves = {key: row for key, row in previous.items() if key[0] == "mnl_mean"}
    runs = {key: row for key, row in old_runs.items() if key[0] == "mnl_mean"}
    source_hashes = check_shared_inputs(source_dirs(args.project))
    cohorts = {}
    n_fits, max_score = 0, 0.0
    for budget in BUDGETS:
        folder = HERE / f"budget_{budget:02}"
        intermediate = budget not in (BUDGETS[0], BUDGETS[-1])
        methods = METHODS[1:] if args.adaptive_prefixes_only and intermediate else METHODS
        records, count, score = check_budget_fits(folder, budget, methods, PREVIOUS, source_hashes, cohorts)
        n_fits += count
        max_score = max(max_score, score)
        panel, panel_runs = panel_metrics(folder, budget, methods, records)
        curves.update(panel)
        runs.update(panel_runs)

    pooled, per_run = shared.attainments(curves, runs, PREVIOUS, old_runs)
    for row in pooled:
        row["prior_4096_minimum_budget"] = row.pop("prior_2048_minimum_budget")
        row["prior_4096_n_reached"] = row.pop("prior_2048_n_reached")
    ordered_keys = [key for key in product(GROUPS, METHODS, BUDGETS) if key in curves]
    run_rows = [dict(endpoint=endpoint, method=method, budget=budget, replicate=rep,
                     rmse=runs[endpoint, method, budget][rep])
                for endpoint, method, budget in ordered_keys for rep in ROUNDS]
    if not args.verify_only:
        for stem, rows in (
            ("budget_curves", [curves[key] for key in ordered_keys]),
            ("comparison_9_questions", shared.at_nine(curves, runs)),
            ("panel_mmnl_draw_sensitivity", compare_draws(previous, curves, old_runs, runs)),
            ("minimum_pooled", pooled),
            ("minimum_per_run", per_run),
            ("per_run_rmse", run_rows),
        ):
            shared.write_csv(HERE / f"{stem}.csv", rows)
    print(f"Verified {n_fits} panel MMNL fits and {len(run_rows)} method-budget-family-replication records. "
          f"Max projected score {max_score:.4g}.")


if __name__ == "__main__":
    main()
