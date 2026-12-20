"""Add Non-graph/Bayesian to a completed GNN experiment without rerunning GNN.

Example:
    python code/compare_methods.py --reference code/outputs/gnn2-cpu-n500-rep5-single-20261124 \
        --output code/outputs/gnn2-vs-nongraph-bayesian-20261124

The original GNN and full-response fits remain untouched. New methods reuse
their cohorts, protocol, source files, identification basis and fitting settings.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import fields, replace
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import experiment as exp
from estimation import panel_arrays, identify_mean_parameters, population_probabilities


PATH_FIELDS = ("output_dir", "data_dir", "samples_dir", "handoff_dir", "bayesian_dir", "generator_dir", "learner_split_path")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def matched_config(reference, output):
    original = read_json(reference / "manifest.json")
    if original["status"] != "completed" or original.get("training_failures"):
        raise ValueError("Reference experiment must have completed successfully")
    values = dict(original["config"])
    if set(values) != {field.name for field in fields(exp.ExperimentConfig)}:
        raise ValueError("Reference configuration schema differs from current code")
    for name in PATH_FIELDS:
        if values[name] is not None:
            values[name] = Path(values[name])
    values["scenarios"] = tuple(values["scenarios"])
    values["methods"] = ("non_graph", "bayesian")
    values["output_dir"] = output
    config = exp.ExperimentConfig(**values)
    if config.prediction_holdout != 0 or config.response_mode != "bank":
        raise ValueError("This matched extension currently supports the Project bank/no-holdout protocol")
    for name, digest in original["source_sha256"].items():
        if exp._fingerprint(exp.PROJECT_ROOT / name) != digest:
            raise ValueError(f"Reference source changed: {name}")
    return config, original


def validate_matching(reference, original, prepared):
    saved = read_json(reference / "split.json")
    for split, key in (("train", "train_uuids"), ("validation", "validation_uuids"), ("test", "test_uuids")):
        if list(prepared[key]) != saved[split]:
            raise ValueError(f"The {split} UUIDs differ from the reference")
    protocol = json.loads(json.dumps(prepared["protocol"]))
    if protocol != original["protocol"] or prepared["sample_hashes"] != original["sample_hashes"]:
        raise ValueError("Question protocol or evaluation cohorts differ from the reference")


def fit_new_methods(reference_case, samples, surveys, bank, prepared, config, rep, scenario):
    full_questions = [prepared["protocol"][row["context"]]["available"] for row in samples]
    full_answers = [[bank[row["uuid"]][q] for q in questions] for row, questions in zip(samples, full_questions)]
    x, z, y, uuids = panel_arrays(samples, full_questions, full_answers, prepared["task_records"])
    basis = identify_mean_parameters(x)
    if list(basis.names) != reference_case["active_features"]:
        raise ValueError("Identification basis differs from the reference")
    result = deepcopy(reference_case)
    result["reused_fits"] = ["graph", "full"]
    for key in ("graph", "full"):
        fit = result["fits"][key]
        if not fit["converged"] or fit["seed"] != config.seed + 1000 + rep or fit["l2"] != config.estimator_l2:
            raise ValueError("Reference fit is not compatible with this extension")
        if scenario == "mmnl" and fit["draws"] != config.integration_draws:
            raise ValueError("Reference integration settings differ")
    for method, survey in surveys.items():
        history = survey["histories"]
        if [row["uuid"] for row in history] != list(uuids):
            raise ValueError("Survey respondents differ from the reference")
        xi, zi, yi, ui = panel_arrays(samples, [row["questions"] for row in history],
                                      [row["choices"] for row in history], prepared["task_records"])
        fit = exp._safe_fit(xi, zi, yi, ui, basis, scenario, config, rep)
        if fit.get("mean") is not None:
            fit["mean_error"] = {name: value - result["mean_truth_in_identified_basis"][name]
                                 for name, value in fit["mean"].items()}
            fit["sd_error"] = {name: value - result["sd_truth"][name] for name, value in fit["sd"].items()}
        result["fits"][method] = fit
        exp._progress(f"rep={rep}/{scenario}/{method} final fit converged={fit['converged']}")
    probabilities = {name: population_probabilities(fit, x, z, uuids,
                        draws=config.integration_draws, seed=config.seed + 7000 + rep)
                     for name, fit in result["fits"].items() if fit["converged"]}
    for name, fit in result["fits"].items():
        fit["comparison"] = {}
        for other in result["fits"]:
            if name == other:
                continue
            ref = result["fits"][other]
            if not fit["converged"] or not ref["converged"]:
                fit["comparison"][other] = None
                continue
            difference = {key: fit["mean"][key] - ref["mean"][key] for key in fit["mean"]}
            fit["comparison"][other] = {
                "mean_coefficient_difference": difference,
                "mean_coefficient_difference_rmse": float(np.sqrt(np.mean(np.square(list(difference.values()))))),
                "sd_difference": {key: fit["sd"][key] - ref["sd"][key] for key in fit["sd"]},
                "marginal_probability_mean_absolute_difference": float(np.abs(probabilities[name] - probabilities[other]).mean())}
    return result


def paired_metrics(cases):
    output = {}
    for scenario in ("mnl", "mmnl"):
        scenario_cases = [case for case in cases if case["scenario"] == scenario]
        output[scenario] = {}
        for other in ("non_graph", "bayesian"):
            output[scenario]["graph_minus_" + other] = {}
            for group in ("mean", "sd"):
                valid = [case for case in scenario_cases if all(case["fits"].get(name, {}).get("converged")
                         for name in ("graph", other))]
                differences = []
                for case in valid:
                    graph = case["fits"]["graph"][group + "_error"]
                    alternative = case["fits"][other][group + "_error"]
                    if graph:
                        differences.append(float(np.mean([graph[name] ** 2 - alternative[name] ** 2 for name in graph])))
                if differences:
                    output[scenario]["graph_minus_" + other][group] = {
                        "n_paired_repeats": len(differences), "per_repeat_mse_difference": differences,
                        "mean_mse_difference": float(np.mean(differences)),
                        "mcse": float(np.std(differences, ddof=1) / np.sqrt(len(differences))) if len(differences) > 1 else None}
    return output


def run_matched_comparison(reference: Path, output: Path):
    config, original = matched_config(reference, output)
    if output.exists():
        raise FileExistsError("Choose a new comparison output directory")
    output.mkdir(parents=True)
    started = time.perf_counter()
    torch.set_num_threads(config.num_threads)
    manifest = {"status": "preparing", "config": exp.asdict(config), "reference_run": str(reference.resolve()),
                "reused": "GNN and full-response estimates, without refitting",
                "reference_manifest_sha256": exp._fingerprint(reference / "manifest.json"),
                "reference_source_sha256": original["source_sha256"], "training_failures": {}}
    exp._json(output / "manifest.json", manifest)
    try:
        prepared = exp.prepare_experiment(config)
        validate_matching(reference, original, prepared)
        manifest.update(status="training", matched_split=True, protocol=prepared["protocol"],
                        sample_hashes=prepared["sample_hashes"])
        exp._json(output / "manifest.json", manifest)
        exp._json(output / "split.json", read_json(reference / "split.json"))
        cases, surveys_summary = [], []
        for scenario in config.scenarios:
            data = prepared["datasets"][scenario]
            model_dir = output / "models" / scenario
            model_dir.mkdir(parents=True)
            learner = exp.train_learner("non_graph", data, prepared["protocol"], prepared["tasks"], config, model_dir)
            reference_checkpoint = torch.load(reference / "models" / scenario / "graph.pt", weights_only=True, map_location="cpu")
            checkpoint = torch.load(model_dir / "non_graph.pt", weights_only=True, map_location="cpu")
            if checkpoint["bootstrap_indices"] != reference_checkpoint["bootstrap_indices"]:
                raise ValueError("Non-graph and GNN bootstraps differ")
            exp._progress(f"{scenario}: fitting team Bayesian prior on the common 180-person training split")
            prior = exp.train_bayesian_prior(data, prepared["task_records"], config, model_dir)
            manifest["status"] = "surveying"
            exp._json(output / "manifest.json", manifest)
            for rep, samples in prepared["cohorts"].items():
                bank = exp._bank_for_repeat(data, samples, config, prepared["task_records"], rep)
                surveys = {}
                for method in config.methods:
                    exp._progress(f"rep={rep}/{scenario}/{method}: {len(samples)} people x 9 questions")
                    generator_type = "mnl" if scenario == "mnl" else "panel_mmnl"
                    path = output / "surveys" / f"responses_rep{rep:02d}_{generator_type}_{method}.csv"
                    survey = exp.run_survey(samples, scenario, method, bank, prepared["protocol"], prepared["tasks"],
                        prepared["task_records"], learner if method == "non_graph" else None, config, path, prior)
                    validation = subprocess.run([sys.executable, str(config.handoff_dir / "validate_and_convert.py"),
                        str(path), "--expect-respondents", str(len(samples)), "--expect-per-context", str(config.per_context)],
                        capture_output=True, text=True)
                    if validation.returncode:
                        raise ValueError(validation.stderr)
                    survey["team_csv_validated"] = True
                    surveys[method] = survey
                    surveys_summary.append({"replicate": rep, "scenario": scenario,
                        **{key: value for key, value in survey.items() if key not in ("histories", "prediction_details")}})
                reference_case = read_json(reference / "estimates" / f"rep{rep:02d}_{scenario}.json")
                result = fit_new_methods(reference_case, samples, surveys, bank, prepared, config, rep, scenario)
                cases.append(result)
                exp._json(output / "estimates" / f"rep{rep:02d}_{scenario}.json", result)
        combined_config = replace(config, methods=("graph", "non_graph", "bayesian"))
        aggregate = exp.aggregate_recovery(cases, combined_config)
        exp._json(output / "recovery_summary.json", aggregate)
        exp._json(output / "paired_summary.json", paired_metrics(cases))
        exp._json(output / "survey_summary.json", surveys_summary)
        manifest.update(status="completed", seconds=time.perf_counter() - started)
        exp._json(output / "manifest.json", manifest)
        exp._write_report(output, combined_config, aggregate, surveys_summary, {**manifest,
            "repeat_interpretation": original["repeat_interpretation"]})
        exp._progress(f"Matched comparison completed: {output}; {manifest['seconds']:.1f} seconds")
        return aggregate
    except Exception as error:
        manifest.update(status="failed", error=repr(error), seconds=time.perf_counter() - started)
        exp._json(output / "manifest.json", manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run_matched_comparison(args.reference, args.output)


if __name__ == "__main__":
    main()
