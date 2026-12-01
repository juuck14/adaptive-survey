#!/usr/bin/env python3
"""Verify and collect the single-model rerun with the original survey runner."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path

from adaptive_survey.team_handoff import read_csv, run_team


def pilot(prepared, checkpoints, output, generator):
    import torch
    torch.set_num_threads(1)
    checkpoint = checkpoints / f"{generator}.pt"
    routes = []
    for accelerated in (False, True):
        directory = output / "pilot" / generator / ("cached" if accelerated else "direct")
        run_team(prepared, generator, "non_graph", 1, directory, checkpoint=checkpoint,
                 limit_per_context=2, accelerated=accelerated)
        _, rows = read_csv(directory / f"responses_rep01_{generator}_non_graph.csv")
        routes.append(rows)
    fields = ("uuid", "context", "task_id", "question_order", "chosen_alternative")
    direct = [tuple(row[key] for key in fields) for row in routes[0]]
    cached = [tuple(row[key] for key in fields) for row in routes[1]]
    if direct != cached:
        raise ValueError("Direct/cached pilot selection or revealed responses differ")
    error = max(abs(float(a["acquisition_score"]) - float(b["acquisition_score"]))
                for a, b in zip(*routes) if a["acquisition_score"])
    if error > 1e-7:
        raise ValueError("Direct/cached pilot acquisition discrepancy exceeds 1e-7")
    result = {"generator": generator, "respondents": 6, "matching_trajectories": True,
              "max_selected_score_absolute_difference": error}
    (output / f"{generator}_pilot.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def collect(prepared, checkpoints, output, generator, replicate, method):
    import torch
    torch.set_num_threads(1)
    result = run_team(prepared, generator, method, replicate, output / "responses",
                      checkpoint=checkpoints / f"{generator}.pt" if method == "non_graph" else None,
                      accelerated=method == "non_graph")
    status_path = output / "responses" / f"{result['run_id']}.run.json"
    status = json.loads(status_path.read_text())
    if method == "non_graph":
        status["policy_version"] += "_single_fullpool_no_bootstrap"
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--original", type=Path)
    source.add_argument("--prepared", type=Path)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepared = args.prepared or args.original / "reproducibility/prepared"
    args.output.mkdir(parents=True, exist_ok=False)
    for generator in ("mnl", "panel_mmnl"):
        pilot(prepared, args.checkpoints, args.output, generator)
    delivery = args.output / "responses"
    delivery.mkdir()
    # Regenerate Fixed verification against this preparation, including cohort hashes.
    with ProcessPoolExecutor(max_workers=args.workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(collect, prepared, args.checkpoints, args.output, generator, rep, method)
                   for generator in ("mnl", "panel_mmnl") for rep in range(1, 11)
                   for method in ("fixed", "non_graph")]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)


if __name__ == "__main__":
    main()
