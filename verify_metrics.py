"""Recompute report metrics from signed errors using only Python's standard library."""
import argparse
import csv
from collections import defaultdict
from itertools import product
import io
import math
from pathlib import Path
from statistics import fmean
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"
sys.path.insert(0, str(ROOT / "evaluation/four_method_sobol4096_20261203"))
import summarize_4096 as m


def calculate(records):
    errors = defaultdict(lambda: defaultdict(dict))
    for row in records:
        key = m.curve_key(row)
        rep, term, error = int(row["replicate"]), row["coefficient"], float(row["error"])
        if term in errors[key][rep] or not term or not math.isfinite(error):
            raise ValueError(f"Invalid coefficient: {key}, {rep}, {term}")
        errors[key][rep][term] = error
    runs, curves, terms = {}, {}, {}
    for key, group in sorted(errors.items()):
        endpoint, method, k = key
        m.require_keys(group, m.ROUNDS, str(key))
        features = terms.setdefault(endpoint, set(group[1]))
        if len(features) != m.GROUPS[endpoint][2] or any(set(r) != features for r in group.values()):
            raise ValueError(f"Inconsistent coefficient sets: {key}")
        bias = fmean(abs(fmean(r[p] for r in group.values())) for p in sorted(features))
        runs[key] = {rep: m.rms(r.values()) for rep, r in group.items()}
        curves[key] = m.curve_row(endpoint, method, k, bias, m.rms(runs[key].values()),
                                  None, 8192 if endpoint in m.PANEL else None)
        del curves[key]["total_sd_bounds"]  # Bound flags are not inferable from errors.
    return curves, runs


def tables(curves, runs):
    m.require_keys(curves, product(m.GROUPS, m.METHODS, m.BUDGETS), "study grid")
    pooled, individual = [], []
    for method, endpoint in product(m.METHODS[1:], m.COMPONENTS):
        def passing(reps):
            return m.qualifying(runs, method, m.COMPONENTS[endpoint], reps)
        shared = passing(m.ROUNDS)
        minimum = m.first(shared)
        by_rep = {rep: passing([rep]) for rep in m.ROUNDS}
        loo = [m.first(passing([i for i in m.ROUNDS if i != omit])) for omit in m.ROUNDS]
        attained = [k for k in loo if k is not None]
        def score(part, policy, k):
            return curves[part, policy, k]["pooled_rmse"] if k else None
        joint = endpoint == "panel_joint"
        pooled.append(dict(
            method=method, endpoint=endpoint, minimum_budget=minimum,
            questions_saved=9-minimum if minimum else None,
            n_reached=sum(bool(ks) for ks in by_rep.values()), n_rounds=len(m.ROUNDS),
            n_reached_at_9=sum(9 in ks for ks in by_rep.values()),
            loo_minimum=min(attained, default=None), loo_maximum=max(attained, default=None),
            n_loo_attained=len(attained), passing_budgets=";".join(map(str, shared)),
            fixed9_rmse=None if joint else score(endpoint, "fixed", 9),
            rmse_at_minimum=None if joint else score(endpoint, method, minimum),
            joint_fixed9_mean_rmse=score("panel_mean", "fixed", 9) if joint else None,
            joint_mean_rmse_at_minimum=score("panel_mean", method, minimum) if joint else None,
            joint_fixed9_sd_rmse=score("panel_sd", "fixed", 9) if joint else None,
            joint_sd_rmse_at_minimum=score("panel_sd", method, minimum) if joint else None))
        for rep, passed in by_rep.items():
            k = m.first(passed)
            individual.append(dict(method=method, endpoint=endpoint, replicate=rep,
                                   minimum_budget=k, questions_saved=9-k if k else None,
                                   passing_budgets=";".join(map(str, passed)), meets_at_9=9 in passed))
    per_run = [dict(endpoint=e, method=method, budget=k, replicate=i, rmse=v)
               for (e, method, k), by_rep in runs.items() for i, v in by_rep.items()]
    return {"budget_curves": list(curves.values()), "per_run_rmse": per_run,
            "comparison_9_questions": m.at_nine(curves, runs),
            "minimum_pooled": pooled, "minimum_per_run": individual}


def write_tables(output, results):
    output.mkdir(exist_ok=True, parents=True)
    for name, records in results.items():
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def archive_rows(path, relative):
    """Read only a named CSV in the course archive. No extraction or code execution."""
    with zipfile.ZipFile(path) as archive:
        with archive.open("DS50035_Project_Code/" + relative) as raw:
            with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
                yield from csv.DictReader(stream)


def references(name, handoff=None):
    if handoff:
        folder = "evaluation/four_method_sobol8192_20261203"
        return list(archive_rows(handoff, f"{folder}/{name}.csv"))
    return m.read_csv(REFERENCE / f"{name}.csv")


def signed_errors(handoff=None):
    if handoff:
        for r in archive_rows(handoff, "reference/coefficient_estimates.csv"):
            r["error"] = float(r.pop("estimate")) - float(r.pop("reference"))
            yield r
    else:
        for g in ("mnl", "panel_mmnl"):
            yield from m.read_csv(REFERENCE / f"{g}_errors.csv")


def fixture():
    """An analytic check of aggregation, separate from any study result."""
    for (generator, family, count), method, k, rep in product(
            m.GROUPS.values(), m.METHODS, m.BUDGETS, m.ROUNDS):
        scale = {"fixed": 9, "bayesian": 7, "non_graph": 8, "graph": 10}[method]
        for j in range(count):
            yield dict(generator=generator, family=family, method=method, budget=k,
                       replicate=rep, coefficient=f"term{j}", error=(-1)**rep * scale / k)


def check_fixture(results):
    for row in results["budget_curves"]:
        if row["mean_abs_coefficient_bias"] != 0:
            raise ValueError("Alternating signed errors should cancel")
        if row["method"] == "fixed" and row["budget"] == 9 and row["pooled_rmse"] != 1:
            raise ValueError("Incorrect baseline RMSE")
    for row in results["minimum_pooled"]:
        if row["minimum_budget"] != {"bayesian": 7, "non_graph": 8, "graph": None}[row["method"]]:
            raise ValueError("Incorrect fixture minimum")
    print("PASS  analytic fixture only (no study results)")


def verify(results, handoff=None):
    for name, records in results.items():
        keys = [k for k in ("budget", "generator", "family", "endpoint", "method", "replicate")
                if k in records[0]]
        def key(row):
            return tuple(str(row[k]) for k in keys)
        expected = m.keyed(references(name, handoff), key)
        actual = m.keyed(records, key)
        m.require_keys(actual, expected, name)
        for k, row in actual.items():
            for field, value in row.items():
                ref = expected[k][field]
                ok = (math.isclose(value, float(ref), rel_tol=0, abs_tol=1e-11)
                      if isinstance(value, float) else ("" if value is None else str(value)) == ref)
                if not ok:
                    raise ValueError(f"{name} {k} {field}: {value} != {ref}")
        print(f"PASS  {name}: {len(records)} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write new tables to a fresh directory.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--handoff", type=Path, help="Read the original DS50035_Project_Code.zip locally.")
    source.add_argument("--demo", action="store_true", help="Run an artificial arithmetic check.")
    args = parser.parse_args()
    if not (args.demo or args.handoff or (REFERENCE / "mnl_errors.csv").is_file()):
        parser.error("Supply --handoff PATH/DS50035_Project_Code.zip or use --demo for a self-test.")
    if args.demo:
        if args.output:
            parser.error("The analytic check has no study results to export.")
        check_fixture(tables(*calculate(fixture())))
        return
    results = tables(*calculate(signed_errors(args.handoff)))
    verify(results, args.handoff)
    print("\nK=9 pooled RMSE")
    for r in results["comparison_9_questions"]:
        print(f"{r['generator']:11} {r['family']:10} {r['method']:10} {r['pooled_rmse']:.6f}")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        write_tables(args.output, results)


if __name__ == "__main__":
    main()
