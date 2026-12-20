"""Recheck Non-graph K8 against Fixed K9 with a fresh, common Sobol scramble."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "parameter_recovery_20261121"), str(ROOT / "four_method_sobol4096_20261203")]
import fit_recovery as common
from panel_objective import panel_objective

WARM = ROOT / "four_method_seed2026_comparison_20261203" / "sensitivity_4096"
TARGETS = ((9, "fixed"), (8, "non_graph"))


def refit(delivery, method, budget, replicate, spec, points, seed, point_digest, file_hashes):
    run_id = f"rep{replicate:02}_panel_mmnl_{method}"
    source = delivery / "responses" / f"responses_{run_id}.csv"
    filename = f"{run_id}.json"
    start_path = WARM / f"budget_{budget:02}" / "fits" / filename
    warm = json.loads(start_path.read_text(encoding="utf-8"))
    source_hash = common.digest(source)
    if (source_hash != warm["inputs"]["source_sha256"] or source_hash != file_hashes[run_id]
            or warm["tasks"] != budget * 1500 or warm["stages"][-1]["draws"] != 4096
            or warm["inputs"]["reference_sha256"] != spec.reference_hashes["panel_mmnl"]
            or warm["inputs"]["catalog_sha256"] != spec.catalog_hash):
        raise ValueError(f"Input provenance differs in {run_id}")
    settings = {**warm["inputs"], "draw_power": 13, "base_scramble_seed": seed,
                "sobol_base_points": 4096, "antithetic_draws": True, "draw_sha256": point_digest,
                "warm_start_sha256": common.digest(start_path), "question_budget": budget}
    cache = HERE / f"budget_{budget:02}" / "fits" / filename
    if cache.is_file():
        result = json.loads(cache.read_text(encoding="utf-8"))
        if result["inputs"] == settings:
            return result

    survey = common.Survey(source, run_id, spec, budget)
    if (survey.n, survey.t, survey.rank) != (1500, budget, 30) or survey.cohort_hash != warm["cohort_sha256"]:
        raise ValueError(f"Unexpected panel, rank, or cohort in {run_id}")
    records = warm["coefficient_results"]
    truth = spec.references["panel_mmnl"]
    assert [r["coefficient"] for r in records] == spec.mean_names + spec.random_names
    assert np.array_equal([row["reference"] for row in records], truth)
    initial = np.asarray([r["estimate"] for r in records])
    initial[30:] = np.maximum(initial[30:], .05)
    scale = np.clip(1/np.sqrt(np.maximum((survey.x**2).mean(axis=(0, 1)), .01)), 1, 6)
    estimate, diagnostics = common.optimize(lambda theta: panel_objective(survey, theta, points), initial,
                                            np.r_[scale, [2., 1., 1., 1., 1.]], 5)
    result = {**warm, "inputs": settings, "stages": [{"draws": len(points), **diagnostics}],
              "coefficient_results": [
                  {**r, "estimate": float(value), "error": float(value - reference),
                   "at_sd_bound": bool(i >= 30 and min(value, common.SD_BOUND - value) < 1e-7)}
                  for i, (r, value, reference) in enumerate(zip(records, estimate, truth, strict=True))
              ]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tmp.replace(cache)
    print(f"{run_id} ({budget} tasks): {diagnostics['iterations']} iterations, "
          f"projected score {diagnostics['projected_score_max']:.3g}", flush=True)
    return result


def summarize(results):
    by_key = {(r["method"], r["replicate"]):r for r in results}
    assert len(by_key) == 20
    for rep in range(1, 11):
        baseline, adaptive = (by_key[method, rep] for _, method in TARGETS)
        assert baseline["cohort_sha256"] == adaptive["cohort_sha256"]
        assert baseline["inputs"]["draw_sha256"] == adaptive["inputs"]["draw_sha256"]
    tables = []
    for budget, method in TARGETS:
        subdir = HERE / f"budget_{budget:02}"
        rows = [r for r in results if r["method"] == method]
        common.summarize(rows, subdir, print_overview=False)
        with (subdir / "overview.csv").open(encoding="utf-8-sig", newline="") as stream:
            tables.append(list(csv.DictReader(stream)))
    comparison = []
    for base, adaptive in zip(*tables, strict=True):
        assert base["family"] == adaptive["family"]
        fixed_rmse, adaptive_rmse = float(base["pooled_rmse"]), float(adaptive["pooled_rmse"])
        comparison.append(dict(family=base["family"], n_replicates=10, draws=8192,
                               fixed9_bias=base["mean_abs_coefficient_bias"], non_graph8_bias=adaptive["mean_abs_coefficient_bias"],
                               fixed9_rmse=fixed_rmse, non_graph8_rmse=adaptive_rmse,
                               non_graph_minus_fixed_rmse=adaptive_rmse-fixed_rmse,
                               meets_fixed9_rmse=adaptive_rmse <= fixed_rmse))
    common.write_csv(HERE / "comparison.csv", comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("delivery", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.seed == common.DRAW_SEED:
        parser.error("Choose a new scramble seed for this sensitivity check")
    common.DRAW_SEED = args.seed
    spec = common.Specification(common.GENERATOR, common.HANDOFF)
    points = spec.draws(13)
    assert points.shape == (8192, 5) and np.array_equal(points[:4096], -points[4096:])
    point_digest = hashlib.sha256(points.tobytes()).hexdigest()
    audit = json.loads((args.delivery / "verification/delivery_audit.json").read_text(encoding="utf-8"))
    file_hashes = {record["run_id"]: record["sha256"] for record in audit["run_summaries"]}
    inputs = [(method, budget, rep) for rep in range(1, 11) for budget, method in TARGETS]
    print(f"Fitting {len(inputs)} panels with {len(points)} draws and scramble seed {args.seed}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda job: refit(args.delivery, *job, spec, points, args.seed, point_digest, file_hashes), inputs))
    summarize(results)


if __name__ == "__main__":
    main()
