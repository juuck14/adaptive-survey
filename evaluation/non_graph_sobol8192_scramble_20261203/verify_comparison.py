"""Recompute paired coefficient recovery and reconcile with the previous Sobol settings."""

import csv
import json
import math
from pathlib import Path
from statistics import fmean


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "four_method_seed2026_comparison_20261203" / "panel_mmnl_draw_sensitivity.csv"
ROUNDS = tuple(range(1, 11))
METHODS = {"fixed": 9, "non_graph": 8}
FAMILIES = {"mean": 30, "random_sd": 5}


def read_csv(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(filename, rows):
    with (HERE / filename).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect():
    errors = {}
    truth = {}
    max_projected = 0.
    for rep in ROUNDS:
        cohorts = set()
        draws = set()
        for method, budget in METHODS.items():
            name = f"rep{rep:02}_panel_mmnl_{method}.json"
            result = json.loads((HERE / f"budget_{budget:02}" / "fits" / name).read_text(encoding="utf-8"))
            settings = result["inputs"]
            diagnostic = result["stages"][-1]
            assert (result["respondents"], result["tasks"], result["mean_rank"]) == (1500, 1500 * budget, 30)
            assert diagnostic["draws"] == 8192 and "CONVERGENCE" in diagnostic["status"]
            assert settings["matches_pr_submission_hash"] and settings["draw_power"] == 13
            assert settings["base_scramble_seed"] == 20261203 and settings["sobol_base_points"] == 4096
            max_projected = max(max_projected, diagnostic["projected_score_max"])
            cohorts.add(result["cohort_sha256"])
            draws.add(settings["draw_sha256"])
            for family, count in FAMILIES.items():
                params = {p["coefficient"]:p for p in result["coefficient_results"] if p["family"] == family}
                assert len(params) == count
                values = {name:p["reference"] for name, p in params.items()}
                assert truth.setdefault(family, values) == values
                assert all(math.isfinite(p["estimate"]) for p in params.values())
                errors[method, family, rep] = {name:p["estimate"] - p["reference"] for name, p in params.items()}
        assert len(cohorts) == len(draws) == 1
    return errors, max_projected


def rmse(errors, method, family, rounds):
    return math.sqrt(fmean(e*e for rep in rounds for e in errors[method, family, rep].values()))


def main():
    errors, max_projected = collect()
    previous = read_csv(PREVIOUS)
    summary = []
    paired = []
    comparison = {row["family"]:row for row in read_csv(HERE / "comparison.csv")}
    for family in FAMILIES:
        metrics = {(int(row["draws"]), row["method"]):float(row["pooled_rmse"])
                   for row in previous if row["family"] == family}
        metrics.update({(8192, method):rmse(errors, method, family, ROUNDS) for method in METHODS})
        for n_draws in (2048, 4096, 8192):
            fixed, adaptive = (metrics[n_draws, method] for method in METHODS)
            summary.append(dict(family=family, draws=n_draws, scramble_seed=20261203 if n_draws == 8192 else 20261108,
                                fixed9_rmse=fixed, non_graph8_rmse=adaptive, non_graph_minus_fixed_rmse=adaptive-fixed,
                                meets_fixed9_rmse=adaptive <= fixed))
        for method, metric in (("fixed", "fixed9"), ("non_graph", "non_graph8")):
            beta_names = tuple(errors[method, family, 1])
            bias = fmean(abs(fmean(errors[method, family, rep][name] for rep in ROUNDS)) for name in beta_names)
            assert math.isclose(metrics[8192, method], float(comparison[family][f"{metric}_rmse"]), rel_tol=1e-12)
            assert math.isclose(bias, float(comparison[family][f"{metric}_bias"]), rel_tol=1e-12)
        for replicate in ROUNDS:
            fixed, adaptive = (rmse(errors, method, family, (replicate,)) for method in METHODS)
            paired.append(dict(replicate=replicate, family=family, fixed9_rmse=fixed, non_graph8_rmse=adaptive,
                               non_graph_minus_fixed_rmse=adaptive-fixed, meets_fixed9_rmse=adaptive <= fixed))
    write_csv("comparison_by_draws.csv", summary)
    write_csv("paired_rmse.csv", paired)
    joint = sum(all(row["meets_fixed9_rmse"] for row in paired if row["replicate"] == rep) for rep in ROUNDS)
    omitted_sets = [tuple(r for r in ROUNDS if r != leave_out) for leave_out in ROUNDS]
    loo = sum(all(rmse(errors, "non_graph", family, sample) <= rmse(errors, "fixed", family, sample)
                  for family in FAMILIES) for sample in omitted_sets)
    print(f"20 converged fits, largest projected score {max_projected:.4g}. Joint paired passes: {joint}/10. "
          f"Joint leave-one-out passes: {loo}/10.")


if __name__ == "__main__":
    main()
