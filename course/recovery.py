"""Re-fit study prefixes without the authors' machine-specific intermediate caches."""
import warnings
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "evaluation/parameter_recovery_20261121"),
                str(ROOT / "evaluation/four_method_sobol4096_20261203")]
import fit_recovery as common
from panel_objective import panel_objective
import verify_metrics as metrics

RUN = re.compile(r"responses_(rep(?:0[1-9]|10)_(mnl|panel_mmnl)_(fixed|bayesian|non_graph|graph))\.csv")
DRAW_HASH = "061b0f442499ad3294b0122a7b245cf75096f0af2382df17fd40dddb58c33070"


def panel_stages(spec):
    # Generate the 4,096 warm start and the study's final antithetic integration grid.
    original = common.DRAW_SEED
    try:
        warm = spec.draws(12)
        common.DRAW_SEED = 20261203
        final = spec.draws(13)
    finally:
        common.DRAW_SEED = original
    if final.shape != (8192, 5) or not np.isfinite(final).all() or not np.array_equal(final[:4096], -final[4096:]):
        raise ValueError("Incorrect antithetic Sobol grid")
    actual = hashlib.sha256(final.tobytes()).hexdigest()
    if actual != DRAW_HASH:
        warnings.warn(f"Sobol checksum {actual} differs from archived {DRAW_HASH}. "
                      "This is a new numerical refit. Compare against the archived metrics separately.")
    return warm, final


def fit_one(path, spec, cache, k, grids):
    match = RUN.fullmatch(path.name)
    run_id, generator, method = match.groups()
    cache.mkdir(parents=True, exist_ok=True)
    warm = common.fit(path, match, spec, 11, cache.parent, "rerun", None, budget=k)
    if generator == "mnl":
        return warm
    result_file = cache / (run_id + "_8192.json")
    start_hash = common.digest(cache / (run_id + ".json"))
    grid_hash = hashlib.sha256(grids[-1].tobytes()).hexdigest()
    if result_file.exists():
        saved = json.loads(result_file.read_text())
        if saved["warm_sha256"] == start_hash and saved["inputs"]["draw_sha256"] == grid_hash:
            return saved
    survey = common.Survey(path, run_id, spec, k)
    scale = np.clip(1 / np.sqrt(np.maximum((survey.x**2).mean(axis=(0, 1)), .01)), 1, 6)
    scale = np.r_[scale, [2., 1., 1., 1., 1.]]
    theta = np.asarray([row["estimate"] for row in warm["coefficient_results"]])
    for grid in grids:
        theta[survey.k:] = np.maximum(theta[survey.k:], .05)
        theta, log = common.optimize(lambda t: panel_objective(survey, t, grid), theta, scale, 5)
        warm["stages"].append({"draws": len(grid), **log})
    warm["warm_sha256"] = start_hash
    warm["inputs"].update(draw_power=13, base_scramble_seed=20261203, draw_sha256=grid_hash)
    for row, value in zip(warm["coefficient_results"], theta, strict=True):
        row.update(estimate=float(value), error=float(value - row["reference"]),
                   at_sd_bound=bool(row["family"] == "random_sd" and
                                    min(value, common.SD_BOUND - value) < 1e-7))
    tmp = result_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(warm, allow_nan=False))
    tmp.replace(result_file)
    return warm


def recover(work, methods, generators, budgets, handoff=None):
    spec = common.Specification(work / "Response_Generator_Handoff", common.HANDOFF)
    grids = panel_stages(spec) if "panel_mmnl" in generators else None
    output = work / "recovery"
    errors, cohort_hashes = [], {}
    for generator in generators:
        for rep in range(1, 11):
            for method in methods:
                source = work / "study" / method / generator / f"responses_rep{rep:02}_{generator}_{method}.csv"
                for k in budgets:
                    fit = fit_one(source, spec, output / f"K{k}" / "fits", k, grids)
                    if fit["cohort_sha256"] != cohort_hashes.setdefault(rep, fit["cohort_sha256"]):
                        raise ValueError(f"Cohort mismatch at {source}")
                    for row in fit["coefficient_results"]:
                        errors.append(dict(generator=generator, method=method, replicate=rep,
                                           budget=k, family=row["family"], coefficient=row["coefficient"],
                                           error=row["error"]))
    curves, runs = metrics.calculate(errors)
    if len(curves) == 84:
        tables = metrics.tables(curves, runs)
        target = output / "all"
    else:
        tables = {"budget_curves": list(curves.values())}
        target = output / ("_".join([*generators, *methods, *map(str, budgets)]))
    tables["coefficient_errors"] = errors
    metrics.write_tables(target, tables)
    print(f"Saved {len(curves)} groups to {target}")
    if methods == ["fixed"] and generators == ["mnl"] and budgets == [9]:
        row = curves["mnl_mean", "fixed", 9]
        if handoff:
            ref = next(r for r in metrics.references("comparison_9_questions", handoff)
                       if r["method"] == "fixed" and r["generator"] == "mnl")
        else:
            from course.fixed_mnl import fit, score
            ref = score(fit([9]))["mnl_mean", "fixed", 9]
        for field in ("mean_abs_coefficient_bias", "pooled_rmse"):
            print(f"{field}: {row[field]:.9f}")
            if abs(row[field] - float(ref[field])) > 1e-6:
                raise ValueError(f"Fixed MNL does not match the reference: {field}")
