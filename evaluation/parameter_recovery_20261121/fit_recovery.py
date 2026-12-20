"""Estimate matched SP choice models and compare them with their generators."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc


WORKSPACE_OUTPUT = Path(__file__).resolve().parents[1]
HANDOFF = WORKSPACE_OUTPUT / "survey_team_handoff_20261112"
GENERATOR = WORKSPACE_OUTPUT / "Response_Generator_Handoff"
EXCLUDED = {"MSA_PxGENDunmapped", "MSA_FxGENDunmapped", "ENV_2xEDU_6", "ENV_3xEDU_6"}
GENERATORS = ("mnl", "panel_mmnl")
DRAW_SEED = 20261108
SD_BOUND = 4.0
RUN = re.compile(r"responses_(rep(?:0[1-9]|10)_(mnl|panel_mmnl)_(fixed|bayesian|non_graph))\.csv\Z")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def module_at(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


class Specification:
    def __init__(self, generator_dir, handoff):
        self.generator = module_at(generator_dir / "response_generator.py", "recovery_response_generator")
        self.validator = module_at(handoff / "validate_and_convert.py", "recovery_team_validator")
        self.mean_names = [name for name in self.generator.FEATURES if name not in EXCLUDED]
        self.mean_index = [self.generator.FEATURES.index(name) for name in self.mean_names]
        self.random_names = list(self.generator.RANDOM_FEATURES)
        self.alt_index = {a: i for i, a in enumerate(self.generator.ALTERNATIVES)}
        self.references = {}
        self.reference_hashes = {}
        for scenario, name in (("mnl", "mnl"), ("panel_mmnl", "mmnl")):
            path = generator_dir / "models" / f"{name}.json"
            source = json.loads(path.read_text(encoding="utf-8"))
            if source["feature_names"] != list(self.generator.FEATURES):
                raise ValueError("Generator feature names/order do not match")
            if name == "mmnl" and source["random_features"] != self.random_names:
                raise ValueError("Random-coefficient order does not match")
            self.references[scenario] = np.asarray(source["mean_coefficients"])[self.mean_index]
            if name == "mmnl":
                self.references[scenario] = np.r_[self.references[scenario], source["random_sd"]]
            self.reference_hashes[scenario] = digest(path)
        _, catalog = self.validator.read_csv(handoff / "task_catalog.csv")
        self.catalog = {}
        for row in catalog:
            self.catalog.setdefault(row["task_id"], []).append({k: int(row[k]) for k in self.generator.ATTRIBUTES})
        self.catalog_hash = digest(handoff / "task_catalog.csv")

    def draws(self, power):
        candidates = ["NONE_ASC", *self.generator.ATTRIBUTES]
        points = qmc.Sobol(len(candidates), scramble=True, seed=DRAW_SEED).random_base2(power-1)
        selected = [candidates.index(name) for name in self.random_names]
        z = ndtri(points[:, selected].clip(1e-10, 1-1e-10))
        return np.concatenate((z, -z))

    def design(self, key):
        task, context, values = key
        person = dict(zip(self.generator.PERSON_FIELDS, values))
        return self.generator._features(self.catalog[task], context, person)


class Survey:
    def __init__(self, path, run_id, specification, budget=9):
        self.specification = specification
        _, rows, _, _ = specification.validator.validate(path, expect_respondents=1500, expect_per_context=500)
        panels = {}
        groups = {}
        keys = {}
        for row in rows:
            if row["run_id"] != run_id:
                raise ValueError(f"Run ID differs from filename: {path.name}")
            order = int(row["question_order"])
            if order > budget:
                continue
            person = tuple(int(row[name]) for name in specification.generator.PERSON_FIELDS)
            design_key = (row["task_id"], row["context"], person)
            group = groups.setdefault(design_key, len(groups))
            panel = panels.setdefault(row["uuid"], [None] * budget)
            panel[order - 1] = (group, specification.alt_index[row["chosen_alternative"]])
            keys[row["uuid"]] = (row["sample_id"], row["context"], person)
        if len(panels) != 1500 or any(None in panel for panel in panels.values()):
            raise ValueError(f"Expected exactly 1,500 complete respondent panels in {path.name}")
        x_full = np.array([specification.design(key) for key in groups])
        excluded_index = [i for i, name in enumerate(specification.generator.FEATURES) if name in EXCLUDED]
        if x_full[..., excluded_index].any():
            raise ValueError("An excluded profile interaction has support. Reassess the common comparison basis.")
        self.x = np.ascontiguousarray(x_full[..., specification.mean_index])
        self.k = len(specification.mean_names)
        contrasts = (self.x[:, :3] - self.x[:, 3:]).reshape(-1, self.k)
        self.rank = int(np.linalg.matrix_rank(contrasts))
        if self.rank != self.k:
            raise ValueError(f"Run {run_id} has design-contrast rank {self.rank}, expected {self.k}")
        none = np.broadcast_to([0., 0., 0., 1.], x_full.shape[:-1])
        random_index = [specification.generator.FEATURES.index(name) for name in specification.random_names[1:]]
        self.r = np.stack([none, *(x_full[..., i] for i in random_index)], axis=-1)
        pairs = np.array([panels[uuid] for uuid in sorted(panels)], dtype=np.int32)
        self.indices = np.ascontiguousarray(4 * pairs[..., 0] + pairs[..., 1])
        self.n, self.t = self.indices.shape
        self.size = self.n * self.t
        self.g = len(groups)
        self.counts = np.bincount(self.indices.ravel(), minlength=4*self.g).reshape(self.g, 4)
        cohorts = [(uuid, *keys[uuid]) for uuid in sorted(keys)]
        self.cohort_hash = hashlib.sha256(json.dumps(cohorts).encode("utf-8")).hexdigest()
        self.x_matrix = np.ascontiguousarray(self.x.reshape(-1, self.k))
        self.r_matrix = np.ascontiguousarray(self.r.reshape(4*self.g, -1))
        self.draw_batch = 64
        respondent_index = np.repeat(np.arange(self.n), self.t)
        self.choices_by_respondent = csr_matrix(
            (np.ones(self.size), (respondent_index, self.indices.ravel())),
            shape=(self.n, 4*self.g),
        )
        self.respondents_by_choice = self.choices_by_respondent.T.tocsr()

    @staticmethod
    def log_probs(v):
        v -= v.max(axis=-1, keepdims=True)
        v -= np.log(np.exp(v).sum(axis=-1, keepdims=True))
        return v

    def mnl(self, beta):
        log_p = self.log_probs((self.x_matrix @ beta).reshape(self.g, 4))
        residual = self.counts - self.counts.sum(axis=-1, keepdims=True)*np.exp(log_p)
        return -float(np.sum(log_p*self.counts))/self.size, -(residual.ravel() @ self.x_matrix)/self.size

    def panel(self, theta, z):
        fixed = self.x_matrix @ theta[:self.k]
        sd = theta[self.k:]
        panel_logs = []
        probabilities = []
        batch = self.draw_batch
        for start in range(0, len(z), batch):
            taste = z[start:start+batch] * sd
            v = (fixed + taste @ self.r_matrix.T).reshape(len(taste), self.g, 4)
            log_p = self.log_probs(v).reshape(len(taste), 4*self.g)
            panel_logs.append((self.choices_by_respondent @ np.ascontiguousarray(log_p.T)).T)
            probabilities.append(np.exp(v))
        conditional = np.concatenate(panel_logs, axis=0)
        marginal = logsumexp(conditional, axis=0)
        posterior = np.exp(conditional - marginal)
        mean_score = np.zeros((self.g, 4))
        sd_score = np.zeros(len(sd))
        for start, prob in zip(range(0, len(z), batch), probabilities):
            n_batch = len(prob)
            stop = start + n_batch
            weights = np.ascontiguousarray(posterior[start:stop].T)
            counts = (self.respondents_by_choice @ weights).T.reshape(prob.shape)
            residual = counts - counts.sum(axis=-1, keepdims=True)*prob
            mean_score += residual.sum(axis=0)
            sd_score += ((residual.reshape(n_batch, -1) @ self.r_matrix) * z[start:stop]).sum(axis=0)
        loss = (np.log(len(z)) - marginal.mean()) / self.t
        return float(loss), -np.r_[mean_score.ravel() @ self.x_matrix, sd_score]/self.size


def optimize(objective, initial, scale, positive, *, maxiter=140):
    k = len(initial) - positive
    bounds = [(None, None)]*k + [(0., SD_BOUND/s) for s in scale[k:]]

    def scaled(v):
        loss, grad = objective(v * scale)
        return loss, grad * scale

    result = minimize(scaled, initial/scale, method="L-BFGS-B", jac=True, bounds=bounds,
                      options={"maxiter": maxiter, "maxcor": 20, "ftol": 2e-11, "gtol": 1e-6, "maxls": 30})
    estimate = result.x * scale
    projected = result.jac.copy() / scale
    sds = estimate[k:]
    boundary = ((sds < 1e-7) & (projected[k:] > 0)) | ((sds > SD_BOUND-1e-7) & (projected[k:] < 0))
    projected[k:][boundary] = 0
    stopping = float(np.max(np.abs(projected)))
    if not np.isfinite(estimate).all() or (not result.success and stopping > 1e-5):
        raise RuntimeError(f"No convergence ({result.message}, projected score {stopping:.2g})")
    return estimate, {"loss_per_task": float(result.fun), "status": str(result.message),
                      "iterations": int(result.nit), "projected_score_max": stopping}


def fit(path, match, spec, power, output, provenance, audit, budget=9):
    run_id, scenario, method = match.groups()
    source_hash = digest(path)
    submission_match = source_hash == audit.get(run_id) if audit else None
    if submission_match is False and provenance == "original":
        raise ValueError(f"Hash mismatch against submitted PR records: {path.name}")
    key = {"source_sha256": source_hash, "reference_sha256": spec.reference_hashes[scenario],
           "catalog_sha256": spec.catalog_hash, "provenance": provenance, "draw_power": power,
           "matches_pr_submission_hash": submission_match}
    if budget != 9:
        key["question_budget"] = budget
    cache = output / "fits" / f"{run_id}.json"
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["inputs"] == key:
            return saved
    survey = Survey(path, run_id, spec, budget)
    scales = np.clip(1/np.sqrt(np.maximum((survey.x**2).mean(axis=(0, 1)), .01)), 1, 6)
    mnl, mnl_log = optimize(survey.mnl, np.zeros(survey.k), scales, 0)
    estimate, stages = mnl, [mnl_log]
    if scenario == "panel_mmnl":
        scales = np.r_[scales, [2.0, 1., 1., 1., 1.]]
        estimate = np.r_[mnl, [1.5, .35, .35, .35, .35]]
        for draw_power in sorted({min(power, 8), power}):
            z = spec.draws(draw_power)
            estimate[survey.k:] = np.maximum(estimate[survey.k:], .05)
            estimate, status = optimize(lambda t: survey.panel(t, z), estimate, scales, 5)
            stages.append({"draws": len(z), **status})
    reference = spec.references[scenario]
    names = spec.mean_names + (spec.random_names if scenario == "panel_mmnl" else [])
    families = ["mean"]*survey.k + (["random_sd"]*5 if scenario == "panel_mmnl" else [])
    result = {"inputs": key, "run_id": run_id, "replicate": int(run_id[3:5]), "generator": scenario,
              "method": method, "respondents": survey.n, "tasks": survey.size, "mean_rank": survey.rank,
              "cohort_sha256": survey.cohort_hash, "stages": stages,
              "coefficient_results": [{"family": family, "coefficient": name, "reference": float(truth),
                                       "estimate": float(value), "error": float(value-truth),
                                       "at_sd_bound": bool(family == "random_sd" and min(value, SD_BOUND-value) < 1e-7)}
                                      for family, name, truth, value in zip(families, names, reference, estimate)]}
    temp = cache.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temp.replace(cache)
    print(f"{run_id}: {stages[-1]['iterations']} iterations; loss {stages[-1]['loss_per_task']:.6f}", flush=True)
    return result


def summarize(results, output, *, print_overview=True):
    keys = ("run_id", "replicate", "generator", "method")
    coefficients, runs, grouped, fit_by_pair = [], [], {}, {}
    for result in results:
        context = {key: result[key] for key in keys}
        fit_by_pair[result["replicate"], result["generator"], result["method"]] = result
        family_rows = {}
        for row in result["coefficient_results"]:
            coefficients.append({**context, **row})
            family_rows.setdefault(row["family"], []).append(row)
        for family, rows in family_rows.items():
            errors = np.array([row["error"] for row in rows])
            runs.append({**context, "family": family, "n_parameters": len(rows),
                         "signed_mean_error": float(errors.mean()), "mae": float(np.abs(errors).mean()),
                         "rmse": float(np.sqrt(np.mean(errors**2))),
                         "sd_bounds": sum(row["at_sd_bound"] for row in rows)})
            grouped.setdefault((result["generator"], result["method"], family), []).append(rows)
    overview, by_coef = [], []
    for (generator, method, family), run_rows in sorted(grouped.items()):
        errors = np.array([[row["error"] for row in rows] for rows in run_rows])
        bias = errors.mean(axis=0)
        rmse = np.sqrt(np.mean(errors**2, axis=0))
        base = {"generator": generator, "method": method, "family": family, "n_replicates": len(run_rows)}
        overview.append({**base, "n_parameters": errors.shape[1], "mean_abs_coefficient_bias": float(np.abs(bias).mean()),
                         "pooled_rmse": float(np.sqrt(np.mean(errors**2))),
                         "mean_round_rmse": float(np.sqrt(np.mean(errors**2, axis=1)).mean()),
                         "total_sd_bounds": sum(row["at_sd_bound"] for rows in run_rows for row in rows)})
        by_coef.extend({**base, "coefficient": row["coefficient"], "reference": row["reference"],
                        "bias": float(b), "rmse": float(r)} for row, b, r in zip(run_rows[0], bias, rmse))
    run_lookup = {(r["replicate"], r["generator"], r["method"], r["family"]): r for r in runs}
    paired = []
    three_methods = any(run["method"] == "bayesian" for run in runs)
    comparisons = (("fixed", "bayesian"), ("fixed", "non_graph"), ("bayesian", "non_graph")) if three_methods else (("fixed", "non_graph"),)
    for (rep, gen, method, family), row in sorted(run_lookup.items()):
        for first, second in comparisons:
            match = (rep, gen, second, family)
            if method != first or match not in run_lookup:
                continue
            a, b = (fit_by_pair[rep, gen, m] for m in (first, second))
            if a["cohort_sha256"] != b["cohort_sha256"]:
                raise ValueError(f"Cohort mismatch in paired comparison {rep}, {gen}")
            other = run_lookup[match]
            base = {"generator": gen, "replicate": rep, "family": family}
            difference = other["rmse"] - row["rmse"]
            if three_methods:
                paired.append({**base, "method_a": first, "method_b": second, "rmse_a": row["rmse"],
                               "rmse_b": other["rmse"], "rmse_b_minus_a": difference})
            else:
                paired.append({**base, "fixed_rmse": row["rmse"], "non_graph_rmse": other["rmse"],
                               "non_graph_minus_fixed_rmse": difference})
    for name, rows in (("overview", overview), ("per_run", runs), ("per_coefficient", by_coef),
                       ("estimates", coefficients), ("paired_rmse", paired)):
        write_csv(output / f"{name}.csv", rows)
    if print_overview:
        print(json.dumps(overview, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", type=Path)
    parser.add_argument("--bayesian-responses", type=Path, help="Validated Bayesian delivery directory, 20 additional runs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--handoff", type=Path, default=HANDOFF)
    parser.add_argument("--generator-dir", type=Path, default=GENERATOR)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--fixed-reconstructed", action="store_true")
    parser.add_argument("--power", type=int, default=11, help="Sobol power, defaults to 2,048 antithetic draws")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument("--budgets", type=int, nargs="+", choices=range(3, 10),
                        help="Refit each requested chronological prefix and save into budget_NN subdirectories")
    args = parser.parse_args()
    if args.power < 8 or args.workers < 1:
        parser.error("Choose at least 256 draws and at least one worker")
    if args.fixed_reconstructed and args.bayesian_responses:
        parser.error("Three-method comparisons require original response files")
    cohort_methods = ("fixed",) if args.fixed_reconstructed else ("fixed", "non_graph")
    input_folders = [(args.responses, cohort_methods)]
    if args.bayesian_responses:
        input_folders.append((args.bayesian_responses, ("bayesian",)))
    files = []
    for folder, methods in input_folders:
        found = [(p, RUN.fullmatch(p.name)) for p in sorted(folder.glob("responses_rep*.csv"))]
        if args.fixed_reconstructed:
            found = [(p, m) for p, m in found if m and m.group(3) == "fixed"]
        expected = {f"rep{rep:02d}_{gen}_{method}" for rep in range(1, 11)
                    for gen in GENERATORS for method in methods}
        if len(found) != len(expected) or any(m is None or m.group(1) not in expected for _, m in found):
            raise ValueError(f"Expected the {len(expected)} specified runs in {folder}, found {len(found)} files")
        files.extend(found)
    spec = Specification(args.generator_dir, args.handoff)
    audit = None
    if args.audit:
        metadata = json.loads(args.audit.read_text(encoding="utf-8"))
        audit = {r["run_id"]: r["sha256"] for r in metadata["run_summaries"]}
    provenance = "fixed_reconstructed" if args.fixed_reconstructed else "original"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for budget in sorted(set(args.budgets or [9])):
            output = args.output / f"budget_{budget:02}" if args.budgets else args.output
            (output / "fits").mkdir(parents=True, exist_ok=True)

            def run(pair):
                path, match = pair
                return fit(path, match, spec, args.power, output, provenance,
                           None if match.group(3) == "bayesian" else audit, budget)

            print(f"Estimating {budget} questions per respondent", flush=True)
            results = list(pool.map(run, files))
            summarize(results, output, print_overview=args.budgets is None)


if __name__ == "__main__":
    main()
