"""Rebuild simulation inputs from a private, verified original preparation."""
import argparse
import csv
import json
import hashlib
from pathlib import Path

from course.prepare import ROOT, rows, check
from evaluation.Response_Generator_Handoff import response_generator as gen
from evaluation.parameter_recovery_20261121.fit_recovery import EXCLUDED


def stream(uid, tag):
    key = f"2026\0{uid}\0{tag}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=16).digest(), "big")


def write(file, names, records):
    with file.open("x", encoding="ascii", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(names)
        writer.writerows(records)


def export(work, dest):
    # Retain order-based joins and the exact random streams. Do not export UUIDs.
    strata = list(rows(work / "human_joint_distribution_607.csv"))
    by_profile = {tuple(int(r[k]) for k in gen.PERSON_FIELDS): r["stratum_id"] for r in strata}
    rosters = {}
    for name in ["train", "validation", "reserved_respondent"]:
        rosters[name] = [r["uuid"] for r in rows(work / (name + "_uuids.csv"))]
    uuids = sorted(u for group in rosters.values() for u in group)
    indices = {uid: i for i, uid in enumerate(uuids, 1)}
    if len(indices) != 15907 or len(indices) != len(uuids):
        raise ValueError("Unexpected cohort size or overlap")
    groups = {r["uuid"]: by_profile[tuple(int(r[k]) for k in gen.PERSON_FIELDS)]
              for r in rows(work / "nemotron_mapped.csv") if r["uuid"] in indices}
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "weights.csv", ["stratum", "weight"],
          ((s["stratum_id"], s["human_n"]) for s in strata))
    write(dest / "learners.csv", ["split", "index"],
          ((name, indices[u]) for name in ["train", "validation"] for u in rosters[name]))
    for rep in range(1, 11):
        schedule = []
        for row in rows(work / f"sampled_respondents_rep{rep:02}.csv"):
            uid = row["uuid"]
            raw = json.dumps([20261118, uid, row["context"]], ensure_ascii=False).encode()
            tie_seed = int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")
            raw = f"2026|pilot|{rep}|{uid}".encode()
            sort_key = int.from_bytes(hashlib.sha256(raw).digest()[:8], "little")
            schedule.append((rep, row["sample_id"], indices[uid], tie_seed, sort_key))
        write(dest / f"assignments_{rep:02}.csv",
              ["round", "sample_id", "index", "tie_seed", "graph_sort_key"], schedule)
    def record(uid):
        bayes = int.from_bytes(hashlib.sha256(f"2026|{uid}".encode()).digest()[:8], "little")
        return (indices[uid], groups[uid], stream(uid, "mnl-choice"), stream(uid, "mmnl-choice"),
                stream(uid, "mmnl-taste"), bayes)
    for i in range(0, len(uuids), 800):
        write(dest / f"streams_{i//800+1:02}.csv",
              ["index", "stratum", "mnl_choice_seed", "panel_choice_seed", "taste_seed", "particle_seed"],
              map(record, uuids[i:i+800]))
    name = "Response_Generator_Handoff/models/mmnl.json"
    check(work / name, name)
    panel = json.loads((work / name).read_text())
    target = [("mean", t, v) for t, v in zip(panel["feature_names"], panel["mean_coefficients"], strict=True)
              if t not in EXCLUDED]
    target.extend(("random_sd", t, v) for t, v in zip(panel["random_features"], panel["random_sd"], strict=True))
    write(dest / "panel_calibration.csv", ["family", "term", "generating_value"], target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--destination", type=Path, default=ROOT / "outputs/rebuilt-design")
    args = parser.parse_args()
    export(args.work, args.destination)
