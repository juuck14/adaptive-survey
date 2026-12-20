"""Build the three local input layouts from a single copy of the study files."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PINNED = json.loads((ROOT / "configs/input_sha256.json").read_text())
SPLIT_BANK = "Nemotron_Split_80_10_10.zip"
PROFILE = "nemotron_mapped.csv"
REFERENCE = "Response_Generator_Handoff"


def check(path, name):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != PINNED[name]:
            raise ValueError(f"{name}: expected the unmodified study input (including line endings)")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def cohort_ids(profiles, samples):
    """Mirror gnn/code/experiment.select_learner_split with the human607 preset."""
    from adaptive_survey.schema import PERSON_FIELDS

    def profile(row):
        return tuple(int(row[k]) for k in PERSON_FIELDS)

    def rank(uid):
        digest = hashlib.sha256(f"2026|learner-split|{uid}".encode()).digest()
        return int.from_bytes(digest[:8], "little"), uid

    excluded = {r["uuid"] for r in rows(samples / "reserved_respondent_uuids.csv")}
    support = {profile(r) for r in rows(samples / "human_joint_distribution_607.csv")}
    eligible = sorted((r["uuid"] for r in rows(profiles)
                       if r["uuid"] not in excluded and profile(r) in support), key=rank)
    return {"train": eligible[:1200], "validation": eligible[1200:1500], "test": sorted(excluded)}


def select_bank(archive, work, groups):
    """Read all archive partitions. The study's two learner cohorts supersede the old split."""
    from adaptive_survey.team_handoff import response_streams

    membership = {u: k for k, ids in groups.items() for u in ids}
    if len(membership) != 15907:
        raise ValueError("Expected disjoint 1,200 / 300 / 14,407 cohorts")
    with (work / "split.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["uuid", "split"])
        writer.writerows(membership.items())
    with response_streams(archive) as (streams, _), \
            (work / "synthetic_responses_full.csv").open("w", newline="") as bank, \
            (work / "train.csv").open("w", newline="") as train, \
            (work / "test.csv").open("w", newline="") as test:
        writers = [csv.writer(f) for f in (bank, train, test)]
        header = None
        counts = dict.fromkeys(membership, 0)
        for stream in streams:
            reader = csv.reader(stream)
            fields = next(reader)
            if header is None:
                header = fields
                for w in writers:
                    w.writerow(fields)
            if header != fields:
                raise ValueError("Response schema differs across partitions")
            pos = fields.index("uuid")
            for row in reader:
                uid = row[pos]
                split = membership.get(uid)
                if split is None:
                    continue
                counts[uid] += 1
                writers[0].writerow(row)
                if split in ("train", "test"):
                    writers[1 if split == "train" else 2].writerow(row)
        if set(counts.values()) != {54}:
            raise ValueError("Missing or duplicate response rows")


def prepare(data, work):
    from adaptive_survey.team_handoff import prepare_team

    if work.exists():
        raise FileExistsError(f"Use a fresh work directory: {work}")
    for name in (PROFILE, SPLIT_BANK, "samples/human_joint_distribution_607.csv",
                 "samples/reserved_respondent_uuids.csv", "samples/sampling_manifest_10rep.json"):
        check(data / name, name)
    work.mkdir(parents=True)
    samples = data / "samples"
    for name in ["human_joint_distribution_607.csv", "reserved_respondent_uuids.csv",
                 "sampling_manifest_10rep.json", *(f"sampled_respondents_rep{i:02}.csv" for i in range(1, 11))]:
        shutil.copyfile(samples / name, work / name)
    shutil.copyfile(data / PROFILE, work / PROFILE)
    shutil.copyfile(ROOT / "bayesian/sp_tasks.json", work / "sp_tasks.json")
    # Extract only the required JSON files. Never execute source from the downloaded ZIP.
    gen = work / REFERENCE
    (gen / "models").mkdir(parents=True)
    shutil.copyfile(ROOT / "evaluation" / REFERENCE / "response_generator.py", gen / "response_generator.py")
    with zipfile.ZipFile(data / (REFERENCE + ".zip")) as archive:
        for model in ["mnl", "mmnl"]:
            name = f"{REFERENCE}/models/{model}.json"
            (work / name).write_bytes(archive.read(name))
            check(work / name, name)
    groups = cohort_ids(work / PROFILE, work)
    for split in ("train", "validation"):
        name = f"{split}_uuids.csv"
        with (work / name).open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows([[u] for u in ["uuid", *groups[split]]])
        check(work / name, name)
        if (data / name).exists():
            check(data / name, name)
    (work / "pretraining_split.json").write_text(json.dumps(
        {k: groups[k] for k in ("train", "validation")}))
    print("Both ordered learner lists match the recorded CSV checksums.", flush=True)
    select_bank(data / SPLIT_BANK, work, groups)
    summary = prepare_team(work, ROOT / "configs/team_20261112", work / "prepared",
                           train_uuids=work / "train_uuids.csv",
                           validation_uuids=work / "validation_uuids.csv")
    if summary["indexed_rows"] != 346842 or summary["training_evaluation_overlap"]:
        raise ValueError(summary)
    print(summary, flush=True)
