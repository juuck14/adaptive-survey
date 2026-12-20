"""Refit each Panel MMNL prefix with 4,096 Sobol points, initialized at its 2,048-point fit."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "parameter_recovery_20261121")]
import fit_recovery as common
import numpy as np
from panel_objective import panel_objective

PRIMARY = ROOT / "four_method_seed2026_comparison_20261203"
ARCHIVES = {
    "fixed": (ROOT / "question_budget_recovery_20261124", ROOT / "parameter_recovery_three_methods_20261124"),
    "bayesian": (ROOT / "fixed_bayesian_question_budget_20261202", ROOT / "bayesian_parameter_recovery_20261202"),
    "non_graph": (PRIMARY, ROOT / "non_graph_seed2026_recovery_20261203"),
    "graph": (ROOT / "four_method_question_budget_20261125", ROOT / "graph_code_review_20261124"),
}
SENSITIVITY = {("fixed", 9), ("non_graph", 8)}


def source_dirs(project):
    return {
        "fixed": project / "adaptive_survey_submission_20261120/responses",
        "bayesian": project / "Bayesian_Adaptive_Design_New/Bayesian_Adaptive_Design/survey_results",
        "non_graph": project / "adaptive_survey_submission_seed2026_20261202/responses",
        "graph": project / "GNNcode/code/outputs/gnn2-slide-n1200-v300-n500-rep10-single-20261124/surveys",
    }


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def refit(task, folders, spec, draws):
    k, method, rep = task
    run_id = f"rep{rep:02}_panel_mmnl_{method}"
    name = f"{run_id}.json"
    prefixes, nine = ARCHIVES[method]
    earlier = load((nine if k == 9 else prefixes / f"budget_{k:02}") / "fits" / name)
    source = folders[method] / f"responses_{run_id}.csv"
    source_hash = common.digest(source)
    assert earlier["inputs"]["source_sha256"] == source_hash and earlier["inputs"]["draw_power"] == 11

    if (method, k) in SENSITIVITY:
        reused = load(PRIMARY / "sensitivity_4096" / f"budget_{k:02}" / "fits" / name)
        # The Fixed sensitivity used a freshly exported copy with identical modeling rows.
        source = folders["non_graph"] / source.name if method == "fixed" else source
        assert reused["inputs"]["source_sha256"] == common.digest(source)
        assert reused["cohort_sha256"] == earlier["cohort_sha256"]
        return reused

    cache = HERE / f"budget_{k:02}" / "fits" / name
    settings = {**earlier["inputs"], "draw_power": 12,
                "warm_start_draws": 2048, "question_budget": k}
    if cache.is_file():
        result = load(cache)
        if result["inputs"] == settings:
            return result

    survey = common.Survey(source, run_id, spec, k)
    assert (survey.n, survey.t, survey.rank) == (1500, k, 30)
    assert survey.cohort_hash == earlier["cohort_sha256"]
    records = earlier["coefficient_results"]
    truth = spec.references["panel_mmnl"]
    assert [p["coefficient"] for p in records] == spec.mean_names + spec.random_names
    assert np.array_equal(np.asarray([p["reference"] for p in records]), truth)
    initial = np.asarray([p["estimate"] for p in records])
    initial[30:] = np.maximum(initial[30:], .05)
    scales = np.clip(1/np.sqrt(np.maximum((survey.x**2).mean(axis=(0, 1)), .01)), 1, 6)
    scales = np.r_[scales, [2., 1., 1., 1., 1.]]
    estimate, stage = common.optimize(lambda theta: panel_objective(survey, theta, draws), initial, scales, 5)
    coefficients = [
        {**record, "estimate": float(value), "error": float(value - ref),
         "at_sd_bound": bool(i >= 30 and min(value, common.SD_BOUND - value) < 1e-7)}
        for i, (record, ref, value) in enumerate(zip(records, truth, estimate, strict=True))
    ]
    result = {**earlier, "inputs": settings, "stages": [{"draws": len(draws), **stage}],
              "coefficient_results": coefficients}
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temp.replace(cache)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--budgets", type=int, nargs="+", default=[9, 8, 7, 6, 5, 4, 3], choices=range(3, 10))
    args = parser.parse_args()
    folders = source_dirs(args.project)
    spec = common.Specification(common.GENERATOR, common.HANDOFF)
    draws = spec.draws(12)
    assert len(draws) == 4096
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for k in args.budgets:
            methods = ["fixed"] if k == 3 else list(folders)
            tasks = [(k, method, rep) for rep in range(1,11) for method in methods]
            results = list(pool.map(lambda task: refit(task, folders, spec, draws), tasks))
            assert all(len(r["coefficient_results"]) == 35 and r["stages"][-1]["draws"] == 4096
                       and r["tasks"] == k * 1500 for r in results)
            if k == 3:
                results = [{**r, "method": method, "run_id":r["run_id"].removesuffix("fixed")+method}
                           for r in results for method in folders]
            common.summarize(results, HERE/f"budget_{k:02}", print_overview=False)
            print(f"Budget {k} complete: {len(tasks)} Panel MMNL fits", flush=True)


if __name__ == "__main__":
    main()
