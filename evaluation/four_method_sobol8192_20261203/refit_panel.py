"""Refit every Panel MMNL prefix with one shared Sobol scramble of 8,192 draws."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WARM = ROOT / "four_method_sobol4096_20261203"
TARGETED = ROOT / "non_graph_sobol8192_scramble_20261203"
sys.path[:0] = [str(WARM), str(ROOT / "parameter_recovery_20261121")]
import fit_recovery as common
from panel_objective import panel_objective

SEED = 20261203
REUSED = {("fixed", 9), ("non_graph", 8)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def refit(job, folders, spec, draws, point_digest, objective):
    k, method, rep = job
    run_id = f"rep{rep:02}_panel_mmnl_{method}"
    source = folders[method] / f"responses_{run_id}.csv"
    name = f"{run_id}.json"
    source_hash = common.digest(source)
    if (method, k) in REUSED:
        target = read(TARGETED / f"budget_{k:02}" / "fits" / name)
        source = folders["non_graph"] / source.name if method == "fixed" else source
        assert target["inputs"]["source_sha256"] == common.digest(source)
        assert target["inputs"]["base_scramble_seed"] == SEED and target["inputs"]["draw_sha256"] == point_digest
        assert target["inputs"]["catalog_sha256"] == spec.catalog_hash
        assert target["inputs"]["reference_sha256"] == spec.reference_hashes["panel_mmnl"]
        return target

    warm_path = WARM / f"budget_{k:02}" / "fits" / name
    start = read(warm_path)
    assert start["inputs"]["source_sha256"] == source_hash and start["stages"][-1]["draws"] == 4096
    assert start["inputs"]["catalog_sha256"] == spec.catalog_hash
    assert start["inputs"]["reference_sha256"] == spec.reference_hashes["panel_mmnl"]
    settings = {**start["inputs"], "draw_power": 13, "question_budget": k, "base_scramble_seed": SEED,
                "sobol_base_points": 4096, "antithetic_draws": True, "draw_sha256": point_digest,
                "warm_start_draws": 4096, "warm_start_sha256": common.digest(warm_path)}
    target = HERE / f"budget_{k:02}" / "fits" / name
    if target.is_file():
        result = read(target)
        if result["inputs"] == settings:
            return result

    panel = common.Survey(source, run_id, spec, k)
    assert (panel.n, panel.t, panel.rank) == (1500, k, 30)
    assert panel.cohort_hash == start["cohort_sha256"]
    records = start["coefficient_results"]
    truth = spec.references["panel_mmnl"]
    assert [r["coefficient"] for r in records] == spec.mean_names + spec.random_names
    assert np.array_equal([r["reference"] for r in records], truth)
    initial = np.asarray([r["estimate"] for r in records])
    initial[30:] = np.maximum(initial[30:], .05)
    scale = np.clip(1/np.sqrt(np.maximum((panel.x**2).mean(axis=(0, 1)), .01)), 1, 6)
    estimate, state = common.optimize(lambda theta: objective(panel, theta, draws), initial,
                                      np.r_[scale, [2., 1., 1., 1., 1.]], 5)
    result = {**start, "inputs": settings, "objective_module": objective.__module__,
              "stages": [{"draws": len(draws), **state}],
              "coefficient_results": [
                  {**record, "estimate": float(value), "error": float(value - ref),
                   "at_sd_bound": bool(i >= 30 and min(value, common.SD_BOUND - value) < 1e-7)}
                  for i, (record, ref, value) in enumerate(zip(records, truth, estimate, strict=True))
              ]}
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tmp.replace(target)
    print(f"K={k} {run_id}: {state['iterations']} iterations", flush=True)
    return result


def main(objective=panel_objective):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("--workers", type=int, default=10)
    cli.add_argument("--budgets", type=int, nargs="+", default=[9, 8, 7, 6, 5, 4, 3], choices=range(3, 10))
    cli.add_argument("--opencl", action="store_true", help="Use the equivalent FP64 OpenCL likelihood")
    args = cli.parse_args()
    if args.opencl:
        if args.workers != 1:
            cli.error("OpenCL uses one resident survey and requires --workers 1")
        from opencl_panel import panel_objective as objective
    p = args.project
    folders = {
        "fixed": p / "adaptive_survey_submission_20261120/responses",
        "bayesian": p / "Bayesian_Adaptive_Design_New/Bayesian_Adaptive_Design/survey_results",
        "non_graph": p / "adaptive_survey_submission_seed2026_20261202/responses",
        "graph": p / "GNNcode/code/outputs/gnn2-slide-n1200-v300-n500-rep10-single-20261124/surveys",
    }
    common.DRAW_SEED = SEED
    spec = common.Specification(common.GENERATOR, common.HANDOFF)
    draws = spec.draws(13)
    assert draws.shape == (8192, 5) and np.array_equal(draws[:4096], -draws[4096:])
    point_digest = hashlib.sha256(draws.tobytes()).hexdigest()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for k in args.budgets:
            methods = ["fixed"] if k == 3 else list(folders)
            print(f"Starting K={k}, seed {SEED}, {len(draws)} draws", flush=True)
            tasks = [(k, method, rep) for rep in range(1, 11) for method in methods]
            results = list(pool.map(lambda job: refit(job, folders, spec, draws, point_digest, objective), tasks))
            assert all(r["stages"][-1]["draws"] == 8192 and r["tasks"] == k * 1500 for r in results)
            if k == 3:
                results = [{**r, "method": method, "run_id": r["run_id"].removesuffix("fixed") + method}
                           for r in results for method in folders]
            common.summarize(results, HERE / f"budget_{k:02}", print_overview=False)
            print(f"Budget {k} complete", flush=True)


if __name__ == "__main__":
    main()
