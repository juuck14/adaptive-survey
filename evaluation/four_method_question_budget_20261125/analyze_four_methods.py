"""Compare recorded Fixed, Bayesian, Non-graph and GNN survey paths at 3–9 questions."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import combinations
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent
PRIOR_BUDGETS = OUTPUT / "question_budget_recovery_20261124"
PRIOR_NINE = OUTPUT / "parameter_recovery_three_methods_20261124"
GRAPH_REVIEW = OUTPUT / "graph_code_review_20261124"
GRAPH_SURVEYS = (OUTPUT / "GNNcode_Windows" / "code" / "outputs"
                 / "gnn2-slide-n1200-v300-n500-rep10-single-20261124" / "surveys")
GRAPH_NAME = re.compile(r"responses_(rep(?:0[1-9]|10)_(mnl|panel_mmnl)_(graph))\.csv\Z")
METHODS = ("fixed", "bayesian", "non_graph", "graph")

sys.path.insert(0, str(OUTPUT / "parameter_recovery_20261121"))
import fit_recovery as recovery

sys.path.insert(0, str(PRIOR_BUDGETS))
import summarize_budgets as summary


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_fit(fit, run_id, budget, spec):
    if (fit["run_id"] != run_id or fit["tasks"] != budget * 1500 or fit["respondents"] != 1500
            or fit["mean_rank"] != 30 or fit["inputs"].get("question_budget", 9) != budget
            or fit["inputs"]["catalog_sha256"] != spec.catalog_hash
            or fit["inputs"]["reference_sha256"] != spec.reference_hashes[fit["generator"]]
            or fit["inputs"]["draw_power"] != 11):
        raise ValueError(f"Incompatible fit for {run_id} at budget {budget}")


def prefix(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return sorted(tuple(row[k] for k in ("uuid", "question_order", "task_id", "chosen_alternative"))
                      for row in csv.DictReader(f) if int(row["question_order"]) <= 3)


def validated_graph_sources(graph_paths, fixed_responses, spec):
    prior_audit = read_json(GRAPH_REVIEW / "data_audit.json")
    hashes = {row["run_id"]: row["source_sha256"] for row in prior_audit["runs"]}
    graph_nine = {}
    for path in graph_paths:
        match = GRAPH_NAME.fullmatch(path.name)
        run_id = match.group(1)
        fit = read_json(GRAPH_REVIEW / "fits" / f"{run_id}.json")
        check_fit(fit, run_id, 9, spec)
        if recovery.digest(path) != hashes[run_id] or fit["inputs"]["source_sha256"] != hashes[run_id]:
            raise ValueError(f"GNN response differs from independently audited input: {path.name}")
        fixed_id = run_id.removesuffix("graph") + "fixed"
        fixed_file = fixed_responses / f"responses_{fixed_id}.csv"
        fixed = read_json(PRIOR_NINE / "fits" / f"{fixed_id}.json")
        if (recovery.digest(fixed_file) != fixed["inputs"]["source_sha256"]
                or fit["cohort_sha256"] != fixed["cohort_sha256"]):
            raise ValueError(f"Fixed and GNN evaluation inputs do not match: {run_id}")
        graph_prefix = prefix(path)
        if len(graph_prefix) != 4500 or graph_prefix != prefix(fixed_file):
            raise ValueError(f"Common initial question responses differ: {run_id}")
        graph_nine[run_id] = fit
    return graph_nine, hashes


def combine_at_budget(budget, graph_fits, spec):
    folder = PRIOR_NINE if budget == 9 else PRIOR_BUDGETS / f"budget_{budget:02}"
    out = HERE / f"budget_{budget:02}"
    (out / "fits").mkdir(parents=True, exist_ok=True)
    combined = []
    for graph_id, graph in sorted(graph_fits.items()):
        base_id = graph_id.removesuffix("graph")
        cohort = []
        for method in METHODS[:-1]:
            run_id = base_id + method
            fit = read_json(folder / "fits" / f"{run_id}.json")
            check_fit(fit, run_id, budget, spec)
            original = read_json(PRIOR_NINE / "fits" / f"{run_id}.json")
            if (fit["cohort_sha256"] != graph["cohort_sha256"]
                    or fit["inputs"]["source_sha256"] != original["inputs"]["source_sha256"]):
                raise ValueError(f"Incompatible cohort or source for {run_id}")
            cohort.append(fit)
        if budget == 3:
            # The first three rows are exactly the same design and choices for each respondent.
            fit = cohort[0]
            graph = {**fit, "method": "graph", "run_id": graph_id,
                     "inputs": {**graph["inputs"], "question_budget": 3,
                                "identical_initial_fit": str((folder / "fits" / (fit["run_id"] + ".json")).resolve())}}
            (out / "fits" / f"{graph_id}.json").write_text(json.dumps(graph, indent=2), encoding="utf8")
        check_fit(graph, graph_id, budget, spec)
        combined.extend([*cohort, graph])
    recovery.summarize(combined, out, print_overview=False)
    print(f"{budget}: {len(combined)} matched fits", flush=True)


def paired_methods():
    """Report pairs of methods on the same ten evaluation cohorts at each budget."""
    paired = []
    for budget in range(3, 10):
        out = HERE / f"budget_{budget:02}"
        rows = summary.read_csv(out / "per_run.csv")
        lookup = {(r["generator"],r["family"],r["method"],int(r["replicate"])):float(r["rmse"]) for r in rows}
        for gen, family in (("mnl","mean"),("panel_mmnl","mean"),("panel_mmnl","random_sd")):
            for first, second in combinations(METHODS, 2):
                a = [lookup[gen,family,first,r] for r in range(1,11)]
                b = [lookup[gen,family,second,r] for r in range(1,11)]
                pooled_a, pooled_b = summary.rmse(a), summary.rmse(b)
                differences = [y - x for x,y in zip(a,b)]
                paired.append({"budget":budget,"generator":gen,"family":family,
                               "method_a":first,"method_b":second,"rmse_a":pooled_a,"rmse_b":pooled_b,
                               "rmse_b_minus_a":pooled_b-pooled_a,
                               "relative_change_pct":100*(pooled_b/pooled_a-1),
                               "b_lower_rounds":sum(x < -summary.TOL for x in differences),
                               "ties":sum(abs(x) <= summary.TOL for x in differences),"n_rounds":len(a)})
    recovery.write_csv(HERE / "summary" / "same_budget_all_pairs.csv", paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-responses", type=Path, required=True)
    parser.add_argument("--graph-surveys", type=Path, default=GRAPH_SURVEYS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    paths = sorted(path for path in args.graph_surveys.glob("responses_*.csv") if GRAPH_NAME.fullmatch(path.name))
    if len(paths) != 20:
        raise ValueError(f"Expected 20 GNN response files, saw {len(paths)}")
    spec = recovery.Specification(recovery.GENERATOR, recovery.HANDOFF)
    graph_nine, hashes = validated_graph_sources(paths, args.fixed_responses, spec)
    combine_at_budget(9, graph_nine, spec)
    combine_at_budget(3, graph_nine, spec)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for budget in range(8, 3, -1):
            print(f"Refitting GNN paths through question {budget}", flush=True)
            out = HERE / f"budget_{budget:02}"
            (out / "fits").mkdir(parents=True, exist_ok=True)

            def fit(path):
                match = GRAPH_NAME.fullmatch(path.name)
                result = recovery.fit(path, match, spec, 11, out, "graph_team_delivery", None, budget)
                if result["inputs"]["source_sha256"] != hashes[result["run_id"]]:
                    raise ValueError("GNN response input changed during the analysis")
                return result

            fits = {row["run_id"]: row for row in pool.map(fit, paths)}
            combine_at_budget(budget, fits, spec)
    results = summary.summarize(HERE, PRIOR_NINE)
    summary.write_results(results, HERE / "summary")
    paired_methods()


if __name__ == "__main__":
    main()
