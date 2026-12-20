"""Reconstruct the shared study cohorts and potential choices from simulation seeds."""
import csv
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import shutil

import numpy as np

from course.prepare import ROOT, rows, REFERENCE, PROFILE
from evaluation.Response_Generator_Handoff import response_generator as gen
from evaluation.parameter_recovery_20261121.fit_recovery import EXCLUDED

DESIGN = ROOT / "datasets/simulation"
CONTEXT = {"TRA": "transfer", "LAY": "layover", "STO": "stopover"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def calibrations():
    mnl = {r["term"]: float(r["generating_value"]) for r in rows(ROOT / "datasets/fixed_mnl/mnl_truth.csv")}
    panel = defaultdict(dict)
    for r in rows(DESIGN / "panel_calibration.csv"):
        panel[r["family"]][r["term"]] = float(r["generating_value"])
    terms = set(gen.FEATURES) - EXCLUDED
    if set(mnl) != terms or set(panel["mean"]) != terms or set(panel["random_sd"]) != set(gen.RANDOM_FEATURES):
        raise ValueError("Incompatible calibration terms")
    def model(kind, means):
        return dict(model=kind, feature_names=list(gen.FEATURES),
                    mean_coefficients=[means.get(t, 0.) for t in gen.FEATURES])
    return {"mnl": model("mnl", mnl),
            "mmnl": dict(model("mmnl", panel["mean"]), random_features=list(gen.RANDOM_FEATURES),
                         random_sd=[panel["random_sd"][t] for t in gen.RANDOM_FEATURES])}


def read_design():
    strata = json.loads((ROOT / "configs/team_20261112/package_manifest.json").read_text(
        encoding="utf-8-sig"))["profile_strata"]
    profiles = {s["stratum_id"]: s for s in strata}
    seeds = [r for path in sorted(DESIGN.glob("streams_*.csv")) for r in rows(path)]
    if [int(r["index"]) for r in seeds] != list(range(1, 15908)):
        raise ValueError("Incomplete or out-of-order stream assignments")
    return profiles, seeds


def simulate(profiles, seeds, models, tasks):
    """Vectorize the original inverse-CDF draws over 54 tasks, with one taste per panel."""
    @lru_cache(None)
    def utilities(key):
        person = {k: int(profiles[key][k]) for k in gen.PERSON_FIELDS}
        x = np.stack([gen._features(t["alternatives"], t["context"], person) for t in tasks])
        if x[..., [gen.FEATURES.index(t) for t in EXCLUDED]].any():
            raise ValueError("An excluded interaction is active")
        z = np.stack([np.broadcast_to([0., 0., 0., 1.], x.shape[:2]),
                      *(x[..., gen.FEATURES.index(t)] for t in gen.RANDOM_FEATURES[1:])], axis=-1)
        return (x @ models["mnl"]["mean_coefficients"], x @ models["mmnl"]["mean_coefficients"], z)

    def choose(v, seed):
        prob = np.exp(v - v.max(axis=1, keepdims=True))
        cdf = np.cumsum(prob / prob.sum(axis=1, keepdims=True), axis=1)
        cdf /= cdf[:, -1:]
        draws = np.random.default_rng(int(seed)).random((len(tasks), 1))
        return (draws >= cdf).sum(axis=1)

    for r in seeds:
        mnl, mean, z = utilities(r["stratum"])
        taste = np.random.default_rng(int(r["taste_seed"])).normal(size=5) * models["mmnl"]["random_sd"]
        yield choose(mnl, r["mnl_choice_seed"]), choose(mean + z @ taste, r["panel_choice_seed"])


def task_list():
    tasks = sorted(json.loads((ROOT / "bayesian/sp_tasks.json").read_text(encoding="utf-8")),
                   key=lambda t: (int(t["block"]), int(t["cset"])))
    for t in tasks:
        t["context"] = tuple(CONTEXT.values())[(int(t["block"])-1)//2]
    return tasks


# The input bank fingerprint is independent of model fitting and policy choices.
BANK_DIGEST = "0727a0d59ab6d5beed509e208950c2355231eb21122bf6b4146a7c98be052f7a"


def write_csv(path, header, records):
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(records)


def code(i):
    return f"P{int(i):05d}"


def prepare(work):
    """Build all three original data layouts using synthetic indices and fresh draws."""
    from adaptive_survey.team_handoff import prepare_team

    work.mkdir(exist_ok=False, parents=True)
    profiles, seeds = read_design()
    lookup = {code(r["index"]): profiles[r["stratum"]] for r in seeds}
    write_csv(work / PROFILE, ["uuid", *gen.PERSON_FIELDS],
              ([uid, *(s[f] for f in gen.PERSON_FIELDS)] for uid, s in lookup.items()))
    weights = {r["stratum"]: r["weight"] for r in rows(DESIGN / "weights.csv")}
    write_csv(work / "human_joint_distribution_607.csv", ["stratum_id", "human_n", *gen.PERSON_FIELDS],
              ([sid, weights[sid], *(s[f] for f in gen.PERSON_FIELDS)] for sid, s in profiles.items()))
    groups = {"train": [], "validation": []}
    for row in rows(DESIGN / "learners.csv"):
        groups[row["split"]].append(code(row["index"]))
    for split, ids in groups.items():
        write_csv(work / f"{split}_uuids.csv", ["uuid"], ([u] for u in ids))
    (work / "pretraining_split.json").write_text(json.dumps(groups))
    samples = defaultdict(list)
    streams = defaultdict(dict)
    fields = ("stratum_id", "generation", "gender", "education")
    for path in sorted(DESIGN.glob("assignments_*.csv")):
        for r in rows(path):
            rep, name, uid = int(r["round"]), r["sample_id"], code(r["index"])
            context = CONTEXT[name[:3]]
            streams[rep][uid] = [int(r["tie_seed"]), int(r["graph_sort_key"])]
            profile = lookup[uid]
            samples[rep].append([name, uid, context, *(profile[f] for f in fields),
                                 rep, 20261110+rep, *(profile[f] for f in gen.PERSON_FIELDS)])
    reserved = sorted({r[1] for sample in samples.values() for r in sample})
    if len(reserved) != 14407 or set(samples) != set(range(1, 11)):
        raise ValueError("Incorrect evaluation design")
    manifest = dict(unique_uuid_all_replicates=len(reserved), round_files=[],
                    source_files=[dict(file_name=PROFILE, sha256=digest(work / PROFILE))])
    for rep in range(1, 11):
        (work / f"policy_streams_{rep:02}.json").write_text(json.dumps(streams[rep]))
        path = work / f"sampled_respondents_rep{rep:02}.csv"
        write_csv(path, ["sample_id", "uuid", "context", *fields, "replicate_id",
                         "sampling_seed", *gen.PERSON_FIELDS], samples[rep])
        manifest["round_files"].append(dict(file_name=path.name, sha256=digest(path),
                                             replicate_id=rep, sampling_seed=20261110+rep))
    (work / "sampling_manifest_10rep.json").write_text(json.dumps(manifest, indent=2))
    write_csv(work / "reserved_respondent_uuids.csv", ["uuid"], ([u] for u in reserved))
    groups["test"] = reserved
    split = {u: s for s, ids in groups.items() for u in ids}
    if len(split) != sum(map(len, groups.values())) or set(split) != set(lookup):
        raise ValueError("Incorrect or overlapping cohorts")
    write_csv(work / "split.csv", ["uuid", "split"], split.items())
    (work / "particle_seeds.json").write_text(json.dumps(
        {code(r["index"]): int(r["particle_seed"]) for r in seeds if split[code(r["index"])] == "test"}))
    shutil.copyfile(ROOT / "bayesian/sp_tasks.json", work / "sp_tasks.json")
    models = calibrations()
    (work / REFERENCE / "models").mkdir(parents=True)
    shutil.copyfile(ROOT / "evaluation" / REFERENCE / "response_generator.py",
                    work / REFERENCE / "response_generator.py")
    for name, model in models.items():
        (work / REFERENCE / "models" / f"{name}.json").write_text(json.dumps(model))
    tasks = task_list()
    bank = np.asarray(list(simulate(profiles, seeds, models, tasks)), dtype=np.int8)
    if bank.shape != (15907, 2, 54) or hashlib.sha256(bank.tobytes()).hexdigest() != BANK_DIGEST:
        raise ValueError("Regenerated choices differ from the original simulation bank")
    print("Verified all 1,717,956 potential choices across both environments.", flush=True)
    def records(subset):
        for i, uid in enumerate(lookup):
            if subset and split[uid] != subset:
                continue
            for j, task in enumerate(tasks):
                yield (uid, task["context"], task["task_id"], task["block"], task["time_code"],
                       gen.ALTERNATIVES[bank[i, 0, j]], gen.ALTERNATIVES[bank[i, 1, j]])
    for name, subset in (("synthetic_responses_full", None), ("train", "train"), ("test", "test")):
        write_csv(work / f"{name}.csv", ["uuid", "context", "task_id", "block", "time_code",
                                        "mnl_choice", "mmnl_choice"], records(subset))
    info = prepare_team(work, ROOT / "configs/team_20261112", work / "prepared",
                        train_uuids=work / "train_uuids.csv", validation_uuids=work / "validation_uuids.csv")
    if info["indexed_rows"] != 346842 or info["training_evaluation_overlap"]:
        raise ValueError(info)
    print(info, flush=True)
