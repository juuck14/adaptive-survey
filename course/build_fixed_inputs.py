"""Rebuild the grouped synthetic MNL inputs from a locally prepared study."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path

from course.prepare import check, rows, ROOT
from evaluation.Response_Generator_Handoff import response_generator as design
from evaluation.parameter_recovery_20261121 import fit_recovery as recovery


def write(path, header, records):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(records)


def build(work, destination):
    # Read only the simulation inputs. No fitted study output is used here.
    tasks = defaultdict(set)
    for r in rows(recovery.HANDOFF / "task_catalog.csv"):
        tasks[r["context"]].add(r["task_id"])
    profiles = {}
    assignments = defaultdict(list)
    rounds = range(1, 11)
    for rep in rounds:
        seen = set()
        for r in rows(work / f"sampled_respondents_rep{rep:02}.csv"):
            uid, context, group = r["uuid"], r["context"], r["stratum_id"]
            profile = tuple(int(r[name]) for name in design.PERSON_FIELDS)
            if (uid in seen or context not in tasks or int(r["replicate_id"]) != rep
                    or profiles.setdefault(group, profile) != profile):
                raise ValueError("Inconsistent sample or stratum")
            seen.add(uid)
            assignments[uid, context].append((rep, group))
        if len(seen) != 1500:
            raise ValueError("Incomplete sample")
    if sorted(profiles) != [f"S{i:02}" for i in range(1, 21)]:
        raise ValueError("Expected the 20 study strata")

    counts = defaultdict(Counter)
    visited = defaultdict(set)
    for r in rows(work / "test.csv"):
        key = r["uuid"], r["context"]
        if key not in assignments:
            continue
        task, choice = r["task_id"], r["mnl_choice"]
        if task in visited[key] or task not in tasks[key[1]] or choice not in design.ALTERNATIVES:
            raise ValueError("Duplicate or invalid bank entry")
        visited[key].add(task)
        for rep, group in assignments[key]:
            counts[rep, group, task][choice] += 1
    if any(visited[key] != tasks[key[1]] for key in assignments):
        raise ValueError("Missing choices in the evaluation bank")

    model = "Response_Generator_Handoff/models/mnl.json"
    source = json.loads((work / model).read_text(encoding="utf-8"))
    if (work / "particle_seeds.json").exists():
        from course.simulation import calibrations
        if source != calibrations()["mnl"]:
            raise ValueError("Unexpected MNL simulation calibration")
    else:
        check(work / model, model)
    if source["feature_names"] != list(design.FEATURES):
        raise ValueError("Unexpected generator specification")
    destination.mkdir(parents=True, exist_ok=False)
    write(destination / "strata.csv", ["stratum", *design.PERSON_FIELDS],
          ([s, *profiles[s]] for s in sorted(profiles)))
    for context, task_ids in sorted(tasks.items()):
        write(destination / f"{context}.csv", ["round", "task", "stratum", *design.ALTERNATIVES],
              ([rep, task, s, *(counts[rep, s, task][a] for a in design.ALTERNATIVES)]
               for rep, task, s in product(rounds, sorted(task_ids), sorted(profiles))))
    # Only the pre-experiment MNL calibration targets in the common scoring basis.
    write(destination / "mnl_truth.csv", ["term", "generating_value"],
          ((term, number) for term, number in zip(design.FEATURES, source["mean_coefficients"], strict=True)
           if term not in recovery.EXCLUDED))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "outputs/course")
    parser.add_argument("--destination", type=Path, default=ROOT / "outputs/rebuilt-mnl")
    args = parser.parse_args()
    build(args.work, args.destination)
