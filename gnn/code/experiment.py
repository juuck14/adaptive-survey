"""Paired synthetic SP experiments following the 2026-11-12 team handoff.

Entry point: run_experiment(ExperimentConfig(...)); CLI: python code/main.py.
Default Project protocol: one assigned context/person, initial 3 + subsequent 6,
no prediction holdout, fixed blocks 1/3/5, frozen-bank respondent repetitions.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import time
from typing import Mapping

import numpy as np
import torch
from torch.nn import functional as F

from data_loader import (ALTERNATIVES, ATTRIBUTES, CONTEXTS, CONTEXT_TIMES, DEFAULT_DATA_DIR,
                         PROFILE_FIELDS, PROJECT_ROOT, SPLIT_NAMES, SplitData, SurveyData,
                         _fingerprint, _load_profiles, _load_tasks)
from gnn import UserItemGNN, build_graph
from estimation import (FEATURE_NAMES, RANDOM_NAMES, fit_choice_model, identify_mean_parameters,
                        panel_arrays, population_probabilities, stable_seed, summarize_errors,
                        summarize_error_matrix)

REFERENCE_SOURCE = PROJECT_ROOT / "nongraph" / "adaptive-survey-main" / "src"
if str(REFERENCE_SOURCE) not in sys.path:
    sys.path.insert(0, str(REFERENCE_SOURCE))
from adaptive_survey.schema import BasePredictor, Observation, Profile, SurveyState, Task
from adaptive_survey.neural import ChoiceNetwork, NeuralPredictor, collate_requests
from adaptive_survey.training import _build_specs, _make_validation_bank, _sample_example, _loss
from adaptive_survey.acquisition import weighted_js_scores

SAMPLES_DIR = PROJECT_ROOT / "data" / "Synthetic Respondents"
HANDOFF_DIR = PROJECT_ROOT / "docs" / "Survey_Team_Handoff_20261112" / "Survey_Team_Handoff"
BAYES_DIR = PROJECT_ROOT / "Bayesian_Adaptive_Design" / "Bayesian_Adaptive_Design"
METHODS = ("fixed", "bayesian", "non_graph", "graph")
# Frozen selections read from Initial_Tasks_Selection.xlsx / 선정결과, rows 7..12.
INITIAL_BY_BLOCK = {1: (2, 4, 9), 2: (1, 5, 7), 3: (1, 3, 6),
                    4: (2, 4, 9), 5: (1, 3, 9), 6: (3, 6, 8)}


@dataclass(frozen=True)
class ExperimentConfig:
    output_dir: Path = PROJECT_ROOT / "code" / "outputs" / "pilot"
    per_context: int = 30
    repeats: int = 2
    scenarios: tuple[str, ...] = ("mnl", "mmnl")
    methods: tuple[str, ...] = METHODS
    base_blocks: str = "odd"
    budget: int = 9
    prediction_holdout: int = 0
    response_mode: str = "bank"
    train_size: int = 180
    val_size: int = 60
    learner_split_path: Path | None = None
    training_profile_support: str = "all"
    bootstrap_training: bool = True
    ensemble_size: int = 1
    epochs: int = 20
    episodes_per_epoch: int = 128
    batch_size: int = 8
    validation_episodes: int = 120
    patience: int = 7
    learning_rate: float = .001
    gnn_hops: int = 2
    hidden_dim: int = 32
    integration_draws: int = 64
    fit_max_iter: int = 500
    prior_max_iter: int = 500
    particles: int = 128
    estimator_l2: float = 1e-6
    seed: int = 2026
    num_threads: int = 2
    data_dir: Path = DEFAULT_DATA_DIR
    samples_dir: Path = SAMPLES_DIR
    handoff_dir: Path = HANDOFF_DIR
    bayesian_dir: Path = BAYES_DIR
    generator_dir: Path = PROJECT_ROOT / "docs" / "Response Generator"

    def __post_init__(self):
        positive = ("per_context", "repeats", "train_size", "val_size", "ensemble_size", "epochs",
                    "episodes_per_epoch", "batch_size", "validation_episodes", "patience", "gnn_hops",
                    "hidden_dim", "fit_max_iter", "prior_max_iter", "num_threads")
        if any(type(getattr(self, name)) is not int or getattr(self, name) < 1 for name in positive):
            raise ValueError("Counts, model sizes and iteration limits must be positive integers")
        if self.per_context > 500 or self.repeats > 10:
            raise ValueError("The supplied cohorts support at most 500/context and 10 repeats")
        if self.budget != 9 or self.prediction_holdout not in (0, 2):
            raise ValueError("This protocol uses budget 9 and either 0 or 2 prediction holdouts")
        if self.base_blocks not in ("odd", "even") or self.response_mode not in ("bank", "fresh"):
            raise ValueError("Use odd/even base blocks and bank/fresh response mode")
        if not self.scenarios or set(self.scenarios) - {"mnl", "mmnl"} or len(set(self.scenarios)) != len(self.scenarios):
            raise ValueError("Scenarios must be unique mnl/mmnl values")
        if not self.methods or set(self.methods) - set(METHODS) or len(set(self.methods)) != len(self.methods):
            raise ValueError("Unknown or duplicate survey methods")
        if self.integration_draws < 4 or self.integration_draws % 2 or self.particles < 2:
            raise ValueError("Integration draws must be even >=4 and particles >=2")
        if self.learning_rate <= 0 or self.estimator_l2 < 0:
            raise ValueError("Invalid learning rate or estimator regularization")
        if self.training_profile_support not in ("all", "human607"):
            raise ValueError("Training profile support must be all or human607")
        if type(self.bootstrap_training) is not bool:
            raise ValueError("bootstrap_training must be a boolean")


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _progress(message):
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}", flush=True)


def hamilton_quotas(strata, count):
    weights = np.array([int(row["human_n"]) for row in strata], dtype=float)
    if weights.sum() != 607:
        raise ValueError("The reference joint distribution must contain 607 people")
    expected = count * weights / weights.sum()
    quota = np.floor(expected).astype(int)
    order = sorted(range(len(strata)), key=lambda i: (-(expected[i] - quota[i]), strata[i]["stratum_id"]))
    quota[order[:count - int(quota.sum())]] += 1
    return {row["stratum_id"]: int(n) for row, n in zip(strata, quota)}


def load_cohorts(config):
    """Reuse supplied context assignments; small pilots subsample within joint strata."""
    strata = _read_csv(config.samples_dir / "human_joint_distribution_607.csv")
    quotas = hamilton_quotas(strata, config.per_context)
    sampling_manifest = json.loads((config.samples_dir / "sampling_manifest_10rep.json").read_text(encoding="utf-8-sig"))
    expected_hash = {row["replicate_id"]: row["sha256"] for row in sampling_manifest["round_files"]}
    reserved = {row["uuid"] for row in _read_csv(config.samples_dir / "reserved_respondent_uuids.csv")}
    cohorts, hashes = {}, {}
    for rep in range(1, config.repeats + 1):
        path = config.samples_dir / f"sampled_respondents_rep{rep:02d}.csv"
        digest = _fingerprint(path)
        if digest != expected_hash[rep]:
            raise ValueError(f"Cohort hash changed: {path}")
        rows = _read_csv(path)
        if len(rows) != 1500 or len({row["uuid"] for row in rows}) != 1500:
            raise ValueError("Cohort must contain 1500 distinct UUIDs")
        if not {row["uuid"] for row in rows} <= reserved:
            raise ValueError("Cohort is missing from the all-repeat reserved UUID list")
        selected = []
        for context in CONTEXTS:
            for sid, count in quotas.items():
                eligible = [row for row in rows if row["context"] == context and row["stratum_id"] == sid]
                eligible.sort(key=lambda row: (stable_seed(config.seed, "pilot", rep, row["uuid"]), row["uuid"]))
                if len(eligible) < count:
                    raise ValueError(f"Not enough respondents in {context}/{sid}")
                selected.extend(eligible[:count])
        for row in selected:
            row["person"] = {name: int(row[name]) for name in PROFILE_FIELDS}
        if Counter(row["context"] for row in selected) != dict.fromkeys(CONTEXTS, config.per_context):
            raise ValueError("Unequal context cohort sizes")
        cohorts[rep] = selected
        hashes[path.name] = digest
    return cohorts, reserved, quotas, hashes


def load_protocol(config, task_ids, attributes, contexts):
    """Freeze initial sets, Fixed order and optional other-block holdouts pre-survey."""
    protocol = {}
    main_rows = _read_csv(config.handoff_dir / "initial_tasks_main.csv")
    for ci, context in enumerate(CONTEXTS):
        block = ci * 2 + (1 if config.base_blocks == "odd" else 2)
        initial = tuple(f"B{block}_Q{q}" for q in INITIAL_BY_BLOCK[block])
        if config.base_blocks == "odd":
            original = tuple(row["task_id"] for row in main_rows if row["context"] == context)
            if original != initial:
                raise ValueError("Initial task selection differs from the frozen team handoff")
        fixed = initial + tuple(f"B{block}_Q{q}" for q in range(1, 10) if f"B{block}_Q{q}" not in initial)
        pool = tuple(tid for tid, c in zip(task_ids, contexts) if c == ci)
        other_block = ci * 2 + (2 if config.base_blocks == "odd" else 1)
        holdout = ()
        if config.prediction_holdout:
            # Public-attribute diversity only: never inspect evaluation answers.
            other = [i for i, tid in enumerate(task_ids) if tid.startswith(f"B{other_block}_")]
            pairs = [(i, j) for ix, i in enumerate(other) for j in other[ix + 1:]]
            i, j = min(pairs, key=lambda pair: (-float(np.square(attributes[pair[0]] - attributes[pair[1]]).sum()),
                                               task_ids[pair[0]], task_ids[pair[1]]))
            holdout = (task_ids[i], task_ids[j])
        available = tuple(tid for tid in pool if tid not in holdout)
        protocol[context] = {"base_block": block, "initial": initial, "fixed": fixed,
                             "holdout": holdout, "available": available,
                             "subsequent_candidate_count": len(available) - 3}
    return protocol


def _task_objects(task_ids, attributes, contexts, blocks):
    objects, records = {}, {}
    for j, task_id in enumerate(task_ids):
        question = int(task_id.split("_Q")[1])
        context = CONTEXTS[contexts[j]]
        objects[task_id] = Task(task_id, context, int(blocks[j]), question, CONTEXT_TIMES[contexts[j]],
                               tuple(tuple(map(float, row)) for row in attributes[j]))
        records[task_id] = {"task_id": task_id, "block": int(blocks[j]), "cset": question,
                            "context": context, "time_code": CONTEXT_TIMES[contexts[j]],
                            "alternatives": [dict(zip(ATTRIBUTES, map(int, row))) for row in attributes[j, :3]] + [{}]}
    return objects, records


def _load_selected_bank(path, selected, task_ids, scenarios):
    """One streaming pass for both scenarios, retaining only selected UUIDs."""
    lookup = {uuid: i for i, uuid in enumerate(selected)}
    task_index = {tid: j for j, tid in enumerate(task_ids)}
    arrays = {scenario: np.full((len(selected), 54), -1, dtype=np.int8) for scenario in scenarios}
    labels = dict(zip(ALTERNATIVES, range(4)))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        fields = next(reader)
        required = ("uuid", "task_id", "context", "block", "time_code", *[f"{s}_choice" for s in scenarios])
        if len(set(fields)) != len(fields) or not set(required) <= set(fields):
            raise ValueError("Invalid response bank header")
        col = {name: fields.index(name) for name in required}
        for line, row in enumerate(reader, 2):
            if len(row) != len(fields):
                raise ValueError(f"Malformed response bank row {line}")
            user = lookup.get(row[col["uuid"]])
            if user is None:
                continue
            task = task_index.get(row[col["task_id"]])
            if task is None:
                raise ValueError("Unknown response task")
            block = task // 9 + 1
            ci = (block - 1) // 2
            if (row[col["context"]], row[col["block"]], row[col["time_code"]]) != (CONTEXTS[ci], str(block), CONTEXT_TIMES[ci]):
                raise ValueError("Response context/block/time mismatch")
            for scenario in scenarios:
                if arrays[scenario][user, task] != -1:
                    raise ValueError("Duplicate respondent/task in response bank")
                choice = row[col[f"{scenario}_choice"]]
                if choice not in labels:
                    raise ValueError("Invalid alternative in response bank")
                arrays[scenario][user, task] = labels[choice]
    if any((array < 0).any() for array in arrays.values()):
        raise ValueError("Some selected respondents lack complete 54-question responses")
    return arrays


def _generator_module(directory):
    spec = importlib.util.spec_from_file_location("_experiment_truth_generator", directory / "response_generator.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_learner_split(config, uuids, profiles, reserved):
    """Select/verify whole-UUID splits using public profiles only.

    Import an existing Non-graph split to establish identical training people.
    A newly hash-ranked split is reproducible, but is not evidence of identity
    with a baseline whose UUID manifest has not been supplied.
    """
    if len(uuids) != len(profiles) or len(set(uuids)) != len(uuids):
        raise ValueError("Public profile UUIDs must be unique and aligned")
    support = None
    if config.training_profile_support == "human607":
        strata = _read_csv(config.samples_dir / "human_joint_distribution_607.csv")
        if sum(int(row["human_n"]) for row in strata) != 607:
            raise ValueError("The reference joint distribution must contain 607 people")
        support = {tuple(int(row[name]) for name in PROFILE_FIELDS) for row in strata}
    eligible = {uuid for uuid, profile in zip(uuids, profiles)
                if uuid not in reserved and (support is None or tuple(map(int, profile)) in support)}
    imported = config.learner_split_path is not None
    if imported:
        path = Path(config.learner_split_path)
        supplied = json.loads(path.read_text(encoding="utf-8-sig"))
        groups = [supplied.get(name) for name in ("train", "validation")]
        if any(not isinstance(group, list) or any(not isinstance(uuid, str) for uuid in group)
               for group in groups):
            raise ValueError("The split JSON needs train and validation UUID lists")
        train, val = map(tuple, groups)
        if len(train) != config.train_size or len(val) != config.val_size:
            raise ValueError("Imported learner split counts differ from the configured sizes")
        combined = train + val
        if len(set(combined)) != len(combined):
            raise ValueError("Training/validation UUIDs overlap or contain duplicates")
        if not set(combined) <= eligible:
            raise ValueError("Imported learner split includes unknown, evaluation-reserved or unsupported-profile UUIDs")
        provenance = {"selection": "imported_uuid_lists", "source": str(path.resolve()),
                      "sha256": _fingerprint(path),
                      "baseline_uuid_identity": supplied.get("provenance", {}).get(
                          "baseline_uuid_identity", "imported_exact_lists_origin_not_verified")}
    else:
        ranked = sorted(eligible, key=lambda uuid: (stable_seed(config.seed, "learner-split", uuid), uuid))
        if len(ranked) < config.train_size + config.val_size:
            raise ValueError("Insufficient non-reserved, supported-profile training/validation respondents")
        train = tuple(ranked[:config.train_size])
        val = tuple(ranked[config.train_size:config.train_size + config.val_size])
        provenance = {"selection": "public_profile_support_then_fixed_seed_hash_order",
                      "seed": config.seed,
                      "hash_order": "sha256(f'{seed}|learner-split|{uuid}') first 8 bytes, little endian; UUID tie-break",
                      "baseline_uuid_identity": "unverified_without_baseline_uuid_manifest"}
    provenance.update(eligible_respondents=len(eligible), excluded_reserved_count=len(reserved),
                      profile_support=config.training_profile_support,
                      profile_support_categories=len(support) if support is not None else None,
                      train_count=len(train), validation_count=len(val),
                      bootstrap_training=config.bootstrap_training)
    return train, val, provenance


def prepare_experiment(config):
    """Prepare public design, reserved cohorts and one scenario-isolated dataset each."""
    cohorts, reserved, quotas, sample_hashes = load_cohorts(config)
    uuids, profiles = _load_profiles(config.data_dir / "nemotron_mapped.csv")
    task_ids, attributes, contexts, blocks = _load_tasks(config.data_dir / "sp_tasks.json")
    profile_index = {uuid: i for i, uuid in enumerate(uuids)}
    train, val, split_provenance = select_learner_split(config, uuids, profiles, reserved)
    test = tuple(sorted({row["uuid"] for rows in cohorts.values() for row in rows}))
    selected = train + val + test
    for rows in cohorts.values():
        for row in rows:
            if row["uuid"] not in profile_index or not np.array_equal(
                    profiles[profile_index[row["uuid"]]], [row["person"][name] for name in PROFILE_FIELDS]):
                raise ValueError("Sample UUID/profile does not match the public source")
    protocol = load_protocol(config, task_ids, attributes, contexts)
    task_objects, task_records = _task_objects(task_ids, attributes, contexts, blocks)
    # Verify the handed-off public catalog matches the source question bank.
    for row in _read_csv(config.handoff_dir / "task_catalog.csv"):
        q, a = task_ids.index(row["task_id"]), ALTERNATIVES.index(row["alternative"])
        if not np.array_equal(attributes[q, a], [int(row[name]) for name in ATTRIBUTES]):
            raise ValueError("The handoff and response-bank task attributes differ")
    if config.response_mode == "bank":
        _progress(f"Reading response bank for {len(selected)} selected people, both scenarios in one pass")
        answers = _load_selected_bank(config.data_dir / "synthetic_responses_full.csv", selected, task_ids, config.scenarios)
    else:
        # Training and validation generations are fixed, independent of test reps.
        answers = _generate_answers(config, selected, profiles, profile_index, task_records, task_ids, repeat=0)
    selected_profiles = profiles[[profile_index[uuid] for uuid in selected]].copy()
    boundaries = (0, len(train), len(train) + len(val), len(selected))
    datasets = {}
    for scenario in config.scenarios:
        splits = []
        for i, ids in enumerate((train, val, test)):
            sl = slice(boundaries[i], boundaries[i + 1])
            splits.append(SplitData(ids, selected_profiles[sl].copy(), answers[scenario][sl].astype(np.int64)))
        datasets[scenario] = SurveyData(scenario, *splits, task_ids, attributes, contexts, blocks,
                                       len(uuids), len(selected) * 54, config.seed, {})
    return {"cohorts": cohorts, "reserved": reserved, "quotas": quotas, "sample_hashes": sample_hashes,
            "protocol": protocol, "datasets": datasets, "tasks": task_objects, "task_records": task_records,
            "train_uuids": train, "validation_uuids": val, "test_uuids": test,
            "learner_split_provenance": split_provenance}


def _generate_answers(config, selected, profiles, profile_index, tasks, task_ids, repeat):
    module = _generator_module(config.generator_dir)
    arrays = {}
    for scenario in config.scenarios:
        generator = module.ResponseGenerator(scenario)
        array = np.empty((len(selected), len(task_ids)), dtype=np.int8)
        for i, uuid in enumerate(selected):
            person = dict(zip(PROFILE_FIELDS, map(int, profiles[profile_index[uuid]])))
            taste = (generator.draw_person_taste(np.random.default_rng(stable_seed(config.seed, repeat, uuid, "taste")))
                     if scenario == "mmnl" else None)
            for j, tid in enumerate(task_ids):
                task = tasks[tid]
                rng = np.random.default_rng(stable_seed(config.seed, repeat, uuid, scenario, tid))
                choice, _ = generator.sample_response(task["alternatives"], task["context"], person, rng, taste)
                array[i, j] = ALTERNATIVES.index(choice)
        arrays[scenario] = array
    return arrays


def _empty_split():
    return SplitData((), np.empty((0, 9), np.float32), np.empty((0, 54), np.int64))


def _reference_data(data, indices):
    indices = np.asarray(indices, dtype=int)
    group = SplitData(tuple(data.train.uuids[i] for i in indices), data.train.profile_features[indices],
                      data.train.choices[indices])
    return replace(data, train=group, validation=_empty_split(), test=_empty_split())


def _focal_graph(data, indices, state):
    # Remove EVERY copy of the training focal UUID, including bootstrap duplicates.
    selected = [i for i in indices if data.train.uuids[i] != state.profile.uuid]
    reference = _reference_data(data, selected)
    focal = SplitData((state.profile.uuid,), np.array([state.profile.features], dtype=np.float32),
                      np.full((1, 54), -1, dtype=np.int64))
    reference = replace(reference, test=focal)
    graph = build_graph(reference, context=state.context)
    position = {tid: i for i, tid in enumerate(graph.task_ids)}
    graph = graph.with_user_history(len(selected), [position[o.task.task_id] for o in state.history],
                                     [int(o.choice) for o in state.history])
    return graph, len(selected), position


class GraphPredictor(BasePredictor):
    """Frozen GNN with train-only reference states; dynamic histories never cached.

    Cached item layers are exactly the reference-only computation. Each focal
    history reads those layers in a batch, with no focal-to-reference writes.
    This is equivalent to the full UserItemGNN for held-out respondents.
    """
    def __init__(self, models, data, bootstraps):
        self.models = tuple(model.eval().requires_grad_(False) for model in models)
        self._reference = {}
        with torch.inference_mode():
            for member, (model, indices) in enumerate(zip(self.models, bootstraps)):
                for context in CONTEXTS:
                    graph = build_graph(_reference_data(data, indices), context=context)
                    counts = (graph.observed_choices >= 0).sum(1).float()
                    onehot = graph.user_features.new_zeros((graph.num_users, 3))
                    onehot[:, CONTEXTS.index(context)] = 1
                    extra = torch.stack((counts.log1p(), (counts == 0).float()), 1)
                    from gnn import GraphEmbeddings
                    states = GraphEmbeddings(model.user_encoder(torch.cat((graph.user_features, onehot, extra), 1)),
                                             model.item_encoder(graph.item_features))
                    layers = []
                    for _ in range(model.num_hops):
                        layers.append(tuple(layer(states.items) for layer in model.message_passing.item_to_user))
                        states = model.message_passing(graph, states, model.chunk_size)
                    self._reference[member, context] = (graph, tuple(layers), states.items)

    def predict(self, state, tasks):
        return self.predict_many([(state, tasks)])[0]

    @torch.inference_mode()
    def predict_many(self, requests):
        if not requests:
            return []
        output = [np.zeros((len(tasks), 4), dtype=float) for _, tasks in requests]
        for context in CONTEXTS:
            rows = [i for i, (state, _) in enumerate(requests) if state.context == context]
            if not rows:
                continue
            for member, model in enumerate(self.models):
                graph, layers, items = self._reference[member, context]
                lookup = {tid: i for i, tid in enumerate(graph.task_ids)}
                n, q, h = len(rows), graph.num_questions, model.hidden_dim
                answers = torch.full((n, q), -1, dtype=torch.int8)
                profiles = torch.tensor([requests[i][0].profile.features for i in rows], dtype=torch.float32)
                for j, i in enumerate(rows):
                    for obs in requests[i][0].history:
                        answers[j, lookup[obs.task.task_id]] = int(obs.choice)
                observed = (answers >= 0).float()
                chosen = (answers.unsqueeze(-1) == torch.arange(4)).reshape(n, q * 4).float()
                count = observed.sum(1)
                onehot = torch.zeros((n, 3)); onehot[:, CONTEXTS.index(context)] = 1
                extra = torch.stack((count.log1p(), (count == 0).float()), 1)
                user = model.user_encoder(torch.cat((profiles, onehot, extra), 1))
                for i_chosen, i_other in layers:
                    chosen_mean = (chosen @ i_chosen) / count.clamp_min(1).unsqueeze(1)
                    other_mean = (observed @ i_other.reshape(q, 4, h).sum(1) - chosen @ i_other) / (3 * count).clamp_min(1).unsqueeze(1)
                    update = model.message_passing.user_update(torch.cat((user, chosen_mean, other_mean, extra), 1))
                    user = model.message_passing.user_norm(user + update)
                owners, queries, lengths = [], [], []
                for j, i in enumerate(rows):
                    tasks = requests[i][1]
                    if any(task.context != context for task in tasks):
                        raise ValueError("Graph predictor received another context's tasks")
                    lengths.append(len(tasks))
                    owners.extend([j] * len(tasks))
                    queries.extend(lookup[task.task_id] for task in tasks)
                if queries:
                    indices = torch.tensor(queries)[:, None] * 4 + torch.arange(4)
                    features = torch.cat((user[owners, None].expand(-1, 4, -1), items[indices],
                                          graph.item_features[indices, 52:]), -1)
                    probabilities = model.utility(features).squeeze(-1).softmax(-1).numpy().astype(float)
                    offset = 0
                    for i, length in zip(rows, lengths):
                        output[i] += probabilities[offset:offset + length] / len(self.models)
                        offset += length
        for p in output:
            if len(p):
                p /= p.sum(-1, keepdims=True)
        return output


def _graph_loss(model, examples, data, bootstrap):
    losses = []
    for example in examples:
        graph, focal, lookup = _focal_graph(data, bootstrap, example.state)
        queries = [lookup[task.task_id] for task in example.targets]
        logits = model.choice_logits(graph, [focal] * len(queries), queries)
        losses.append(F.cross_entropy(logits, torch.tensor(example.labels, dtype=torch.long)))
    return torch.stack(losses).mean()


def train_learner(kind, data, protocol, tasks, config, output):
    """Matched UUID sampling, episode RNG, validation bank and update budget."""
    training_started = time.perf_counter()
    profiles = {uuid: Profile(uuid, tuple(map(float, row))) for group in (data.train, data.validation)
                for uuid, row in zip(group.uuids, group.profile_features)}
    responses = {(uuid, tid): int(group.choices[i, j])
                 for group in (data.train, data.validation) for i, uuid in enumerate(group.uuids)
                 for j, tid in enumerate(data.task_ids)}
    specs = _build_specs(profiles, tasks, responses, (*data.train.uuids, *data.validation.uuids), None,
                         {c: protocol[c]["available"] for c in CONTEXTS},
                         {c: protocol[c]["initial"] for c in CONTEXTS})
    bank = _make_validation_bank([spec for uuid in data.validation.uuids for spec in specs[uuid]],
                                 config.validation_episodes, 9, config.seed + 900001)
    models, bootstraps, logs = [], [], []
    for member in range(config.ensemble_size):
        member_seed = config.seed + 10007 * (member + 1)
        rng = np.random.default_rng(member_seed)
        torch.manual_seed(member_seed)
        bootstrap = (rng.integers(len(data.train), size=len(data.train)).tolist()
                     if config.bootstrap_training else list(range(len(data.train))))
        model = ChoiceNetwork() if kind == "non_graph" else UserItemGNN(config.hidden_dim, config.gnn_hops)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
        def loss(examples):
            return _loss(model, examples) if kind == "non_graph" else _graph_loss(model, examples, data, bootstrap)
        def validate():
            model.eval()
            total = 0.
            with torch.no_grad():
                for start in range(0, len(bank), config.batch_size):
                    part = bank[start:start + config.batch_size]
                    total += float(loss(part)) * len(part)
            return total / len(bank)
        best_loss = validate()
        best = {name: value.detach().clone() for name, value in model.state_dict().items()}
        stale, best_epoch = 0, 0
        for epoch in range(1, config.epochs + 1):
            model.train()
            train_loss, completed = 0., 0
            while completed < config.episodes_per_epoch:
                size = min(config.batch_size, config.episodes_per_epoch - completed)
                examples = []
                for _ in range(size):
                    uuid = data.train.uuids[bootstrap[int(rng.integers(len(bootstrap)))]]
                    spec = specs[uuid][int(rng.integers(len(specs[uuid])))]
                    examples.append(_sample_example(spec, rng, 9))
                optimizer.zero_grad(set_to_none=True)
                value = loss(examples)
                if not torch.isfinite(value):
                    raise FloatingPointError("Non-finite neural training loss")
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                train_loss += float(value.detach()) * size
                completed += size
            validation_loss = validate()
            improved = validation_loss < best_loss - 1e-5
            if improved:
                best_loss, best_epoch, stale = validation_loss, epoch, 0
                best = {name: value.detach().clone() for name, value in model.state_dict().items()}
            else:
                stale += 1
            logs.append({"member": member, "epoch": epoch, "train_loss": train_loss / completed,
                         "validation_loss": validation_loss, "best": improved})
            if epoch == 1 or epoch % 5 == 0 or stale >= config.patience:
                _progress(f"{data.scenario}/{kind} member={member + 1} epoch={epoch} val_NLL={validation_loss:.5f}")
            if stale >= config.patience:
                break
        model.load_state_dict(best)
        models.append(model)
        bootstraps.append(bootstrap)
        _progress(f"{data.scenario}/{kind} selected epoch={best_epoch}, val_NLL={best_loss:.5f}")
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": kind, "config": json.loads(json.dumps(asdict(config), default=str)),
                "state_dicts": [model.state_dict() for model in models],
                "bootstrap_indices": bootstraps, "train_uuids": list(data.train.uuids),
                "validation_uuids": list(data.validation.uuids),
                "bootstrap_training": config.bootstrap_training,
                "unique_reference_counts": [len(set(indices)) for indices in bootstraps]}, output / f"{kind}.pt")
    _json(output / f"{kind}-training.json", logs)
    _json(output / f"{kind}-timing.json", {"seconds": time.perf_counter() - training_started,
                                          "ensemble_size": config.ensemble_size,
                                          "completed_epochs": len(logs)})
    return (NeuralPredictor(models, num_threads=config.num_threads) if kind == "non_graph"
            else GraphPredictor(models, data, bootstraps))


def _training_design(data, tasks, random_names):
    from choice_model import build_fixed_matrix, build_random_matrix
    x, z = [], []
    for features in data.train.profile_features:
        person = dict(zip(PROFILE_FIELDS, map(int, features)))
        x.append([build_fixed_matrix(tasks[tid], person) for tid in data.task_ids])
        z.append([build_random_matrix(tasks[tid], person, random_names) for tid in data.task_ids])
    return np.asarray(x), np.asarray(z)


def train_bayesian_prior(data, tasks, config, output):
    """Refit the TEAM learner on the SAME allowed training cohort as both NNs.

    Team learner random structures: MNL environment NONE_ASC; MMNL environment
    NONE_ASC/DNS_B/ENG_B/ENV_2. Final recovery estimator always uses the generator's
    five-coefficient structure, independently of the acquisition learner.
    """
    names = ("NONE_ASC",) if data.scenario == "mnl" else ("NONE_ASC", "DNS_B", "ENG_B", "ENV_2")
    x, z = _training_design(data, tasks, names)
    basis = identify_mean_parameters(x)
    fit = fit_choice_model(x, z, data.train.choices, data.train.uuids, basis, scenario="mmnl",
                           draws=config.integration_draws, seed=config.seed,
                           max_iter=config.prior_max_iter, l2=config.estimator_l2, random_names=names)
    _json(output / "bayesian-prior-fit.json", fit)
    if not fit["converged"]:
        raise RuntimeError(f"Bayesian training prior did not converge: {fit['message']}")
    return {"beta": np.asarray(fit["beta_for_prediction"]), "names": names,
            "sd": np.asarray([fit["sd"][name] for name in names]), "fit": fit}


class AnswerOracle:
    """Runner-only answers. Selectors receive neither the oracle nor its bank."""
    def __init__(self, answers, allowed):
        self._answers = dict(answers)
        self.allowed = frozenset(allowed)
        self.revealed = set()

    def reveal(self, task_id):
        if task_id not in self.allowed or task_id in self.revealed:
            raise ValueError("Attempt to reveal a protected, unavailable or repeated question")
        self.revealed.add(task_id)
        return int(self._answers[task_id])


def _prediction_metrics(probabilities, labels):
    p = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if not len(labels):
        return None
    if p.shape != (len(labels), 4) or not np.isfinite(p).all() or not np.allclose(p.sum(1), 1):
        raise ValueError("Invalid held-out choice probabilities")
    return {"log_loss": float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-15, 1)).mean()),
            "brier": float(np.square(p - np.eye(4)[labels]).sum(1).mean()),
            "accuracy": float((p.argmax(1) == labels).mean()), "n_labels": len(labels)}


def run_survey(samples, scenario, method, bank, protocol, tasks, task_records,
               learner, config, output_path, bayesian_prior=None):
    """Run one paired method; every initial and subsequent answer is recorded."""
    from particle_posterior import ParticlePosterior
    from acquisition import select_next_task
    sample_fields = ("sample_id", "uuid", "context", "stratum_id", "generation", "gender", "education",
                     "replicate_id", "sampling_seed", *PROFILE_FIELDS)
    extras = ("schema_version", "run_id", "generator_type", "selection_method", "survey_instance_id",
              "base_block", "task_id", "task_block", "question_in_block", "question_order", "phase",
              "chosen_alternative", "acquisition_score", "selection_time_ms")
    generator_type = "mnl" if scenario == "mnl" else "panel_mmnl"
    rep = int(samples[0]["replicate_id"])
    run_id = f"rep{rep:02d}_{generator_type}_{method}"
    histories, predictions, ess = [], [], []
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_suffix(".csv.partial")
    if output_path.exists() or partial.exists():
        raise FileExistsError("Use a new experiment output directory")
    started = time.perf_counter()
    with partial.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*sample_fields, *extras))
        writer.writeheader()
        for sample in samples:
            uuid, context = sample["uuid"], sample["context"]
            plan = protocol[context]
            oracle = AnswerOracle(bank[uuid], plan["available"])
            state = SurveyState(Profile(uuid, tuple(sample["person"][name] for name in PROFILE_FIELDS)), context)
            posterior = None
            if method == "bayesian":
                posterior = ParticlePosterior.from_gaussian(np.zeros(len(bayesian_prior["names"])),
                    np.diag(bayesian_prior["sd"] ** 2), n_particles=config.particles,
                    seed=stable_seed(config.seed, "particle", uuid))
            asked, answers = [], []
            for order in range(1, config.budget + 1):
                tick = time.perf_counter()
                score = ""
                if order <= 3:
                    tid = plan["initial"][order - 1]
                elif method == "fixed":
                    tid = plan["fixed"][order - 1]
                elif method == "bayesian":
                    candidates = [task_records[tid] for tid in plan["available"] if tid not in asked]
                    tid, score = select_next_task(posterior, candidates, sample["person"], bayesian_prior["beta"],
                                                  bayesian_prior["names"], asked_task_ids=asked,
                                                  heldout_task_ids=plan["holdout"], context=context)
                else:
                    candidates = [tasks[tid] for tid in plan["available"] if tid not in asked]
                    scores = weighted_js_scores(learner, state, candidates).scores
                    maximum = max(scores.values())
                    tid = min(tid for tid, value in scores.items() if value >= maximum - 1e-12)
                    score = scores[tid]
                selection_ms = (time.perf_counter() - tick) * 1000
                answer = oracle.reveal(tid)
                # The update includes every initial answer and every later answer.
                state = state.append(tasks[tid], answer)
                if posterior is not None:
                    posterior.observe(task_records[tid], sample["person"], bayesian_prior["beta"],
                                      bayesian_prior["names"], ALTERNATIVES[answer])
                asked.append(tid); answers.append(answer)
                row = {key: sample[key] for key in sample_fields}
                row.update({"schema_version": "1.0.0", "run_id": run_id, "generator_type": generator_type,
                            "selection_method": method, "survey_instance_id": run_id + "__" + sample["sample_id"],
                            "base_block": plan["base_block"], "task_id": tid, "task_block": tasks[tid].block,
                            "question_in_block": tasks[tid].cset, "question_order": order,
                            "phase": "initial" if order <= 3 else "subsequent",
                            "chosen_alternative": ALTERNATIVES[answer], "acquisition_score": score,
                            "selection_time_ms": selection_ms})
                writer.writerow(row)
            if len(asked) != 9 or len(set(asked)) != 9 or set(asked) != oracle.revealed:
                raise AssertionError("Incorrect question budget or reveal history")
            histories.append({"uuid": uuid, "context": context, "questions": asked, "choices": answers})
            if posterior is not None:
                ess.append(float(posterior.effective_sample_size))
            heldout = plan["holdout"]
            if heldout:
                if posterior is not None:
                    p = np.stack([posterior.predictive_probabilities(task_records[q], sample["person"],
                                 bayesian_prior["beta"], bayesian_prior["names"]) for q in heldout])
                else:
                    p = learner.predict(state, [tasks[q] for q in heldout])
                predictions.append({"uuid": uuid, "context": context, "task_ids": list(heldout),
                                     "probabilities": p.tolist(), "labels": [bank[uuid][q] for q in heldout]})
    partial.replace(output_path)
    probabilities = [p for row in predictions for p in row["probabilities"]]
    labels = [y for row in predictions for y in row["labels"]]
    return {"method": method, "histories": histories, "prediction": _prediction_metrics(probabilities, labels),
            "prediction_details": predictions, "seconds": time.perf_counter() - started,
            "respondents": len(samples), "response_rows": len(samples) * 9,
            "particle_ess_min": min(ess) if ess else None, "particle_ess_median": float(np.median(ess)) if ess else None}


def _bank_for_repeat(data, samples, config, task_records, rep):
    index = {uuid: i for i, uuid in enumerate(data.test.uuids)}
    if config.response_mode == "bank":
        return {row["uuid"]: dict(zip(data.task_ids, map(int, data.test.choices[index[row["uuid"]]]))) for row in samples}
    profiles = data.test.profile_features
    generated = _generate_answers(config, tuple(row["uuid"] for row in samples), profiles, index,
                                   task_records, data.task_ids, repeat=rep)[data.scenario]
    return {row["uuid"]: dict(zip(data.task_ids, map(int, generated[i]))) for i, row in enumerate(samples)}


def _safe_fit(x, z, y, uuids, basis, scenario, config, rep):
    try:
        return fit_choice_model(x, z, y, uuids, basis, scenario=scenario,
                                draws=config.integration_draws, seed=config.seed + 1000 + rep,
                                max_iter=config.fit_max_iter, l2=config.estimator_l2)
    except (ValueError, RuntimeError, FloatingPointError) as error:
        return {"converged": False, "message": str(error), "mean": None, "sd": None,
                "seconds": 0., "n_respondents": len(uuids), "n_observations": int(y.size)}


def evaluate_recovery(samples, surveys, bank, tasks, protocol, scenario, config, rep):
    """Offline common final estimator; protected questions never enter a fit."""
    full_questions = [protocol[row["context"]]["available"] for row in samples]
    full_choices = [[bank[row["uuid"]][q] for q in questions] for row, questions in zip(samples, full_questions)]
    x, z, y, uuids = panel_arrays(samples, full_questions, full_choices, tasks)
    basis = identify_mean_parameters(x)
    # Truth is opened only here, after every policy's trajectories are complete.
    truth = json.loads((config.generator_dir / "models" / f"{scenario}.json").read_text(encoding="utf-8"))
    if truth["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("Generator and final estimator feature coding differ")
    target = basis.transform @ np.asarray(truth["mean_coefficients"])
    mean_truth = dict(zip(basis.names, map(float, target)))
    if scenario == "mmnl" and truth["random_features"] != list(RANDOM_NAMES):
        raise ValueError("Final MMNL random structure differs from generator")
    sd_truth = dict(zip(RANDOM_NAMES, truth["random_sd"])) if scenario == "mmnl" else {}
    fits = {"full": _safe_fit(x, z, y, uuids, basis, scenario, config, rep)}
    for method, survey in surveys.items():
        histories = survey["histories"]
        if [row["uuid"] for row in histories] != list(uuids):
            raise ValueError("Methods do not share the same respondent/context order")
        xi, zi, yi, ui = panel_arrays(samples, [row["questions"] for row in histories],
                                      [row["choices"] for row in histories], tasks)
        fits[method] = _safe_fit(xi, zi, yi, ui, basis, scenario, config, rep)
        _progress(f"rep={rep}/{scenario}/{method} final fit converged={fits[method]['converged']}")
    probabilities = {}
    for name, fit in fits.items():
        if fit.get("mean") is None:
            continue
        fit["mean_error"] = {key: value - mean_truth[key] for key, value in fit["mean"].items()}
        fit["sd_error"] = {key: value - sd_truth[key] for key, value in fit["sd"].items()}
        if fit["converged"]:
            probabilities[name] = population_probabilities(fit, x, z, uuids,
                                                           draws=config.integration_draws,
                                                           seed=config.seed + 7000 + rep)
    for method, fit in fits.items():
        fit["comparison"] = {}
        for reference in ("fixed", "full"):
            other = fits.get(reference)
            if not fit.get("converged") or not other or not other.get("converged"):
                fit["comparison"][reference] = None
                continue
            difference = {key: fit["mean"][key] - other["mean"][key] for key in fit["mean"]}
            fit["comparison"][reference] = {"mean_coefficient_difference": difference,
                "mean_coefficient_difference_rmse": float(np.sqrt(np.mean(np.square(list(difference.values()))))),
                "sd_difference": {key: fit["sd"][key] - other["sd"][key] for key in fit["sd"]},
                "marginal_probability_mean_absolute_difference": float(np.abs(probabilities[method] - probabilities[reference]).mean())}
    return {"replicate": rep, "scenario": scenario, "estimation_scope": "pooled_three_assigned_contexts",
            "active_features": list(basis.names), "unidentified_features": [name for name in FEATURE_NAMES if name not in basis.names],
            "mean_truth_in_identified_basis": mean_truth, "sd_truth": sd_truth, "fits": fits}


def aggregate_recovery(results, config):
    """Retain every attempt; primary MC summaries require ALL repeats to converge."""
    aggregate = {}
    for scenario in config.scenarios:
        cases = [row for row in results if row["scenario"] == scenario]
        methods = {}
        for method in (*config.methods, "full"):
            attempted = [row["fits"].get(method) for row in cases]
            successful = [fit for fit in attempted if fit and fit["converged"]]
            conditional = {}
            group_metrics = {}
            for group in ("mean", "sd"):
                names = sorted({name for fit in successful for name in fit.get(group + "_error", {})})
                conditional[group] = {name: summarize_errors(np.array([fit[group + "_error"][name]
                    for fit in successful if name in fit[group + "_error"]])) for name in names}
                complete = bool(names) and all(set(fit.get(group + "_error", {})) == set(names)
                                               for fit in successful)
                group_metrics[group] = (summarize_error_matrix(np.array([
                    [fit[group + "_error"][name] for name in names] for fit in successful]))
                    if complete else None)
            all_converged = len(successful) == config.repeats and len(cases) == config.repeats
            primary = {group: {name: values for name, values in stats.items()
                               if values["n_repeats"] == config.repeats} for group, stats in conditional.items()}
            methods[method] = {"attempted_repeats": config.repeats, "converged_repeats": len(successful),
                "failure_rate": 1 - len(successful) / config.repeats,
                "primary_bias_rmse": primary if all_converged else None,
                "primary_group_metrics": group_metrics if all_converged else None,
                "conditional_on_convergence": conditional,
                "conditional_group_metrics": group_metrics,
                "messages": [fit["message"] if fit else "survey/training did not complete" for fit in attempted],
                "fit_seconds": sum(fit.get("seconds", 0.) for fit in attempted if fit)}
        # Paired differences compare exactly the same replicate, not independent cohorts.
        paired = {}
        for method in config.methods:
            if method == "fixed":
                continue
            pairs = [(row["fits"].get(method), row["fits"].get("fixed")) for row in cases]
            pairs = [(a, b) for a, b in pairs if a and b and a["converged"] and b["converged"]]
            common = set.intersection(*(set(a["mean_error"]) & set(b["mean_error"]) for a, b in pairs)) if pairs else set()
            paired[method + "_minus_fixed"] = {name: {
                "n_paired_repeats": len(pairs),
                "mean_squared_error_difference": float(np.mean([a["mean_error"][name] ** 2 - b["mean_error"][name] ** 2 for a, b in pairs])),
                "mcse": (float(np.std([a["mean_error"][name] ** 2 - b["mean_error"][name] ** 2 for a, b in pairs], ddof=1)) / np.sqrt(len(pairs)) if len(pairs) > 1 else None)
            } for name in sorted(common)}
        aggregate[scenario] = {"methods": methods, "paired_mean_squared_error": paired}
    return aggregate


def run_experiment(config: ExperimentConfig):
    """Prepare, train, run paired surveys, fit common models and save summaries."""
    output = Path(config.output_dir)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    output.mkdir(parents=True)
    torch.set_num_threads(config.num_threads)
    started = time.perf_counter()
    manifest = {"status": "preparing", "config": asdict(config),
                "repeat_interpretation": ("respondent resampling conditional on one frozen response bank"
                    if config.response_mode == "bank" else "new respondent tastes and response noise per repetition"),
                "initial_selection_source": "Initial_Tasks_Selection.xlsx; human-training MNL 401 / mapped profiles 391",
                "estimation_scope": "pooled_three_assigned_contexts", "truth_access": "generation and final recovery evaluator only",
                "prediction_enabled": bool(config.prediction_holdout), "training_failures": {}}
    _json(output / "manifest.json", manifest)
    try:
        prepared = prepare_experiment(config)
        manifest.update(status="training", protocol=prepared["protocol"],
                        quotas=prepared["quotas"], sample_hashes=prepared["sample_hashes"],
                        learner_split_provenance=prepared["learner_split_provenance"],
                        reserved_respondents=len(prepared["reserved"]),
                        source_sha256={str(path.relative_to(PROJECT_ROOT)): _fingerprint(path) for path in (
                            config.data_dir / "nemotron_mapped.csv", config.data_dir / "sp_tasks.json",
                            config.data_dir / "synthetic_responses_full.csv",
                            config.generator_dir / "models" / "mnl.json", config.generator_dir / "models" / "mmnl.json",
                            Path(__file__), Path(__file__).with_name("gnn.py"), Path(__file__).with_name("estimation.py"))})
        _json(output / "manifest.json", manifest)
        _json(output / "split.json", {"train": prepared["train_uuids"], "validation": prepared["validation_uuids"],
                                      "test": prepared["test_uuids"], "all_repeat_reserved_count": len(prepared["reserved"]),
                                      "provenance": prepared["learner_split_provenance"]})
        recoveries, survey_summary = [], []
        for scenario in config.scenarios:
            data = prepared["datasets"][scenario]
            learners, prior = {}, None
            models_dir = output / "models" / scenario
            models_dir.mkdir(parents=True)
            need_non_graph = "non_graph" in config.methods or ("fixed" in config.methods and config.prediction_holdout)
            if need_non_graph:
                learners["non_graph"] = train_learner("non_graph", data, prepared["protocol"], prepared["tasks"], config, models_dir)
                learners["fixed"] = learners["non_graph"]
            if "graph" in config.methods:
                learners["graph"] = train_learner("graph", data, prepared["protocol"], prepared["tasks"], config, models_dir)
            if "bayesian" in config.methods:
                _progress(f"{scenario}: fitting team Bayesian prior on the common training cohort")
                try:
                    prior = train_bayesian_prior(data, prepared["task_records"], config, models_dir)
                except RuntimeError as error:
                    manifest["training_failures"][scenario + "/bayesian"] = str(error)
                    _progress(str(error))
            manifest["status"] = "surveying"
            _json(output / "manifest.json", manifest)
            for rep, samples in prepared["cohorts"].items():
                bank = _bank_for_repeat(data, samples, config, prepared["task_records"], rep)
                surveys = {}
                for method in config.methods:
                    if method == "bayesian" and prior is None:
                        continue
                    _progress(f"rep={rep}/{scenario}/{method}: {len(samples)} respondents x 9 questions")
                    generator_type = "mnl" if scenario == "mnl" else "panel_mmnl"
                    path = output / "surveys" / f"responses_rep{rep:02d}_{generator_type}_{method}.csv"
                    survey = run_survey(samples, scenario, method, bank, prepared["protocol"], prepared["tasks"],
                                         prepared["task_records"], learners.get(method), config, path, prior)
                    if config.base_blocks == "odd":
                        validation = subprocess.run([sys.executable, str(config.handoff_dir / "validate_and_convert.py"),
                            str(path), "--expect-respondents", str(len(samples)),
                            "--expect-per-context", str(config.per_context)], capture_output=True, text=True)
                        if validation.returncode:
                            raise ValueError(f"Team response CSV validation failed: {validation.stderr}")
                        survey["team_csv_validated"] = True
                    else:
                        survey["team_csv_validated"] = False  # team validator hard-codes odd blocks
                    surveys[method] = survey
                    if survey["prediction_details"]:
                        _json(path.with_suffix(".predictions.json"), survey["prediction_details"])
                    survey_summary.append({"replicate": rep, "scenario": scenario,
                                           **{key: value for key, value in survey.items() if key not in ("histories", "prediction_details")}})
                # Check shared initial answers before any final population estimation.
                common = None
                for survey in surveys.values():
                    signature = [(row["uuid"], row["context"], row["questions"][:3], row["choices"][:3]) for row in survey["histories"]]
                    if common is not None and signature != common:
                        raise AssertionError("Methods received different initial questions or answers")
                    common = signature
                result = evaluate_recovery(samples, surveys, bank, prepared["task_records"],
                                             prepared["protocol"], scenario, config, rep)
                recoveries.append(result)
                _json(output / "estimates" / f"rep{rep:02d}_{scenario}.json", result)
        aggregate = aggregate_recovery(recoveries, config)
        _json(output / "recovery_summary.json", aggregate)
        _json(output / "survey_summary.json", survey_summary)
        manifest.update(status="completed" if not manifest["training_failures"] else "completed_with_missing_methods",
                        seconds=time.perf_counter() - started)
        _json(output / "manifest.json", manifest)
        _write_report(output, config, aggregate, survey_summary, manifest)
        _progress(f"Finished: {output} ({manifest['seconds']:.1f} seconds)")
        return {"output_dir": output, "manifest": manifest, "recovery": aggregate, "surveys": survey_summary}
    except Exception as error:
        manifest.update(status="failed", error=repr(error), seconds=time.perf_counter() - started)
        _json(output / "manifest.json", manifest)
        raise


def _write_report(output, config, aggregate, surveys, manifest):
    lines = ["# Synthetic SP experiment", "",
             f"- Per context: {config.per_context}; repetitions: {config.repeats}; budget: initial 3 + subsequent 6.",
             f"- Blocks: {config.base_blocks}; prediction holdout: {config.prediction_holdout}; GNN hops: {config.gnn_hops}.",
             f"- Responses: {manifest['repeat_interpretation']}.",
             "- Final estimation: pooled across the three assigned contexts; same settings for every method.",
             "- MMNL: five independent Normal random effects; initial and subsequent choices enter each person's panel likelihood.",
             "- Primary coefficient Bias/RMSE are available only if all repetitions converge. Conditional summaries retain explicit effective counts.", "",
             "| Scenario | Method | Fits converged / attempted | Failure rate | Mean-coefficient mean absolute Bias | Mean-coefficient pooled RMSE | SD mean absolute Bias | SD pooled RMSE |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for scenario, data in aggregate.items():
        for method, summary in data["methods"].items():
            metrics = summary["primary_group_metrics"]
            def value(group, metric):
                if not metrics or not metrics[group]:
                    return "—"
                return f"{metrics[group][metric]:.6f}"
            cells = [value(group, metric) for group in ("mean", "sd")
                     for metric in ("mean_absolute_bias", "pooled_rmse")]
            lines.append(f"| {scenario} | {method} | {summary['converged_repeats']} / {summary['attempted_repeats']} | {summary['failure_rate']:.1%} | " + " | ".join(cells) + " |")
    lines += ["", "Per-coefficient Bias, RMSE, repeat SD and MCSE are in recovery_summary.json.",
              "Mean absolute Bias = mean over coefficients of abs(mean replicate error).",
              "Pooled RMSE = sqrt(sum of squared errors / (number of repeats * number of coefficients)). This differs from the mean of coefficient-wise RMSEs in earlier reports.",
              "No holdout means no prediction-accuracy claim. Full-response references exclude protected questions when holdout=2.", ""]
    if "bayesian" in config.methods:
        lines += ["The supplied Bayesian particle/EIG implementation is refitted on the common training cohort. This is a new run, not its published 5,000-person-prior run.", ""]
    if config.prediction_holdout:
        lines += ["| Scenario | Replicate | Method | Log-loss | Brier | Accuracy |", "|---|---:|---|---:|---:|---:|"]
        for row in surveys:
            metric = row["prediction"]
            lines.append(f"| {row['scenario']} | {row['replicate']} | {row['method']} | {metric['log_loss']:.6f} | {metric['brier']:.6f} | {metric['accuracy']:.2%} |")
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
