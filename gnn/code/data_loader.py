"""Load the survey panel for experiment.py using only NumPy and the stdlib.

Example (from experiment.py)::

    from data_loader import load_data

    data = load_data(scenario="mmnl")  # full CSV; select 180 / 60 / 300 people
    x_train = data.train.profile_features  # float32 [180, 9]
    y_train = data.train.choices           # int64   [180, 54]
    tasks = data.task_features             # float32 [54, 4, 13]
    data.save_split("outputs/split.json")
    mnl = load_data(scenario="mnl", split_path="outputs/split.json")

The same UUID stays in one split across all contexts and both scenarios. UUIDs
and task IDs are metadata, never numerical features. ``choices`` contains ground
truth: experiment.py must reveal only collected answers to the predictor/GNN,
and keep held-out answers out of message-passing edges and derived features.

The default source is synthetic_responses_full.csv. For the 300-person sample,
pass responses_path=".../synthetic_responses_all_contexts.csv", test_size=60.
Default counts match the original report, but a new hash split does NOT reproduce
its private UUID cohort or regenerated test answers; use its original files and
split manifest for exact reproduction. No responses are generated here.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "Nemotron_Generator_Integration" / "outputs"
PROFILE_FIELDS = (
    "GEN_Z", "GEND_F", "GEND_O", "GEND_PNO",
    "EDU_1", "EDU_2", "EDU_3", "EDU_5", "EDU_6",
)
ATTRIBUTES = (
    "DNS_B", "DNS_A", "MSA_P", "MSA_F", "WIFI_B", "WIFI_H", "PERF_A",
    "PERF_F", "ENG_B", "ENG_F", "ENV_2", "ENV_3", "CTSA_A",
)
ALTERNATIVES = ("A", "B", "C", "NONE")
CONTEXTS = ("transfer", "layover", "stopover")
CONTEXT_TIMES = ("2H", "12H", "24H")
SPLIT_NAMES = ("train", "validation", "test")
PREDICTION_BUDGETS = (6, 9, 12)
PREFERENCE_BUDGETS = (6, 9, 12, 15, 18)


@dataclass(frozen=True)
class SplitData:
    """Rows are respondents; choices[:, j] corresponds to data.task_ids[j]."""

    uuids: tuple[str, ...]
    profile_features: np.ndarray  # [respondents, 9], float32
    choices: np.ndarray           # [respondents, 54], int64; A=0/B=1/C=2/NONE=3

    def __len__(self) -> int:
        return len(self.uuids)


@dataclass(frozen=True)
class SurveyData:
    scenario: str
    train: SplitData
    validation: SplitData
    test: SplitData
    task_ids: tuple[str, ...]
    task_features: np.ndarray  # [54, 4, 13]; last alternative is NONE (all zeros)
    context_ids: np.ndarray    # [54]; 0=transfer, 1=layover, 2=stopover
    blocks: np.ndarray         # [54]; block numbers 1..6
    available_respondents: int
    response_rows: int
    seed: int
    fingerprints: Mapping[str, str]

    def task_indices(self, context: str) -> np.ndarray:
        """The 18 column indices for one context, in block/question order."""
        if context not in CONTEXTS:
            raise ValueError(f"Unknown context: {context!r}; choose from {CONTEXTS}")
        return np.flatnonzero(self.context_ids == CONTEXTS.index(context))

    def save_split(self, path: str | Path) -> None:
        """Save exact UUID groups and source hashes; refuse to overwrite a file.

        UUID/protocol/fingerprint fields follow the original non-graph manifest
        format. The manifest is independent of the selected response scenario.
        """
        path = Path(path).expanduser()
        payload = {
            "schema_version": 1,
            "seed": self.seed,
            "uuids": {name: list(getattr(self, name).uuids) for name in SPLIT_NAMES},
            "counts": {name: len(getattr(self, name)) for name in SPLIT_NAMES},
            "fingerprints": dict(self.fingerprints),
            "protocol": {"holdout_per_block": 2, "initial_per_block": 2,
                         "budgets": list(PREFERENCE_BUDGETS), "seed": self.seed},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")

    def summary(self) -> dict:
        return {
            "scenario": self.scenario,
            "available_respondents": self.available_respondents,
            "response_rows": self.response_rows,
            "splits": {name: len(getattr(self, name)) for name in SPLIT_NAMES},
            "profile_features": len(PROFILE_FIELDS),
            "task_features_shape": list(self.task_features.shape),
            "alternatives": list(ALTERNATIVES),
            "prediction_budgets": list(PREDICTION_BUDGETS),
            "preference_budgets": list(PREFERENCE_BUDGETS),
        }


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def _csv_rows(path: Path, required: Sequence[str]) -> Iterator[tuple[int, dict]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if not fields or len(fields) != len(set(fields)) or not set(required) <= set(fields):
            raise ValueError(f"{path}: missing or duplicate CSV columns; required: {required}")
        for line, row in enumerate(reader, 2):
            if None in row or any(row.get(key) is None for key in required):
                raise ValueError(f"{path}:{line}: malformed CSV row")
            yield line, row


def _binary(values: Sequence, label: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label}: expected binary attributes") from exc
    if not np.isin(array, (0, 1)).all():
        raise ValueError(f"{label}: expected binary attributes")
    return array.astype(np.float32)


def _load_profiles(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    ids, features, seen = [], [], set()
    for line, row in _csv_rows(path, ("uuid", *PROFILE_FIELDS)):
        uuid = row["uuid"].strip()
        if not uuid or uuid in seen:
            raise ValueError(f"{path}:{line}: empty or duplicate profile UUID")
        values = _binary([row[key] for key in PROFILE_FIELDS], f"{path}:{line}")
        if values[1:4].sum() > 1 or values[4:].sum() > 1:
            raise ValueError(f"{path}:{line}: mutually exclusive profile categories")
        seen.add(uuid)
        ids.append(uuid)
        features.append(values)
    if not ids:
        raise ValueError(f"{path}: no profiles")
    return tuple(ids), np.stack(features)


def _load_tasks(path: Path) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8-sig") as stream:
        records = json.load(stream)
    while isinstance(records, dict) and ("tasks" in records or "sp_tasks" in records):
        records = records["tasks"] if "tasks" in records else records["sp_tasks"]
    if isinstance(records, dict):
        if any(not isinstance(value, dict) for value in records.values()):
            raise ValueError(f"{path}: malformed task mapping")
        records = [dict(value, task_id=value.get("task_id", key)) for key, value in records.items()]
    if not isinstance(records, list) or len(records) != 54:
        raise ValueError(f"{path}: expected 54 tasks (six blocks of nine)")
    parsed = {}
    for record in records:
        try:
            block, question = int(record["block"]), int(record["cset"])
            if float(record["block"]) != block or float(record["cset"]) != question:
                raise ValueError("Noninteger block/question")
            task_id = record["task_id"]
            alternatives = record["alternatives"]
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{path}: malformed task record") from exc
        if not 1 <= block <= 6 or not 1 <= question <= 9 or task_id != f"B{block}_Q{question}":
            raise ValueError(f"{path}: task ID/block/question mismatch")
        context = (block - 1) // 2
        if (record.get("context", CONTEXTS[context]) != CONTEXTS[context]
                or record.get("time_code") != CONTEXT_TIMES[context]):
            raise ValueError(f"{path}: task context/block/time mismatch")
        if task_id in parsed:
            raise ValueError(f"{path}: duplicate task ID")
        if isinstance(alternatives, dict) and set(alternatives) == set(ALTERNATIVES):
            alternatives = [alternatives[key] for key in ALTERNATIVES]
        if not isinstance(alternatives, list) or len(alternatives) != 4:
            raise ValueError(f"{path}: expected ordered A/B/C/NONE alternatives")
        matrix = []
        for index, alternative in enumerate(alternatives):
            if not isinstance(alternative, dict) or (index < 3 and not set(ATTRIBUTES) <= alternative.keys()):
                raise ValueError(f"{path}: missing alternative attributes")
            values = _binary([alternative.get(key, 0) for key in ATTRIBUTES], task_id)
            if index == 3 and values.any():
                raise ValueError(f"{path}: NONE alternative must have zero service attributes")
            if (values[:12].reshape(6, 2).sum(axis=1) > 1).any():
                raise ValueError(f"{path}: mutually exclusive alternative levels")
            matrix.append(values)
        parsed[task_id] = (block, question, context, np.stack(matrix))
    ids = tuple(sorted(parsed, key=lambda key: parsed[key][:2]))
    return (ids, np.stack([parsed[key][3] for key in ids]),
            np.array([parsed[key][2] for key in ids], dtype=np.int64),
            np.array([parsed[key][0] for key in ids], dtype=np.int64))


def _load_responses(path: Path, uuids: tuple[str, ...], task_ids: tuple[str, ...],
                    contexts: np.ndarray, blocks: np.ndarray,
                    scenario: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Stream CSV into compact int8 labels, not millions of Python row objects."""
    user_index = {uuid: index for index, uuid in enumerate(uuids)}
    task_index = {task_id: index for index, task_id in enumerate(task_ids)}
    labels = np.full((len(uuids), len(task_ids)), -1, dtype=np.int8)
    expected = [(CONTEXTS[c], str(b), CONTEXT_TIMES[c]) for c, b in zip(contexts, blocks)]
    required = ("uuid", "context", "task_id", "block", "time_code", "mnl_choice", "mmnl_choice")
    choice_index = {label: index for index, label in enumerate(ALTERNATIVES)}
    rows = 0
    for line, row in _csv_rows(path, required):
        user = user_index.get(row["uuid"].strip())
        task = task_index.get(row["task_id"].strip())
        if user is None or task is None:
            raise ValueError(f"{path}:{line}: unknown respondent UUID or task ID")
        if (row["context"], row["block"], row["time_code"]) != expected[task]:
            raise ValueError(f"{path}:{line}: response context/block/time mismatch")
        if labels[user, task] != -1:
            raise ValueError(f"{path}:{line}: duplicate respondent/task response")
        if any(row[f"{name}_choice"].strip() not in choice_index for name in ("mnl", "mmnl")):
            raise ValueError(f"{path}:{line}: expected A/B/C/NONE response")
        labels[user, task] = choice_index[row[f"{scenario}_choice"].strip()]
        rows += 1
    counts = (labels >= 0).sum(axis=1)
    available = np.flatnonzero(counts)
    if not len(available):
        raise ValueError(f"{path}: no responses")
    if np.any(counts[available] != len(task_ids)):
        raise ValueError(f"{path}: incomplete respondent panel; expected all 54 tasks once")
    return labels, available, rows


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_path(directory: Path, explicit: str | Path | None, names: Sequence[str]) -> Path:
    if explicit is not None:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    for name in names:
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"No {tuple(names)} in {directory}; pass an explicit file path")


def load_data(
    data_dir: str | Path = DEFAULT_DATA_DIR, *, scenario: str = "mmnl",
    train_size: int | None = 180, val_size: int = 60, test_size: int = 300,
    seed: int = 2026, split_path: str | Path | None = None,
    profiles_path: str | Path | None = None, tasks_path: str | Path | None = None,
    responses_path: str | Path | None = None,
) -> SurveyData:
    """Load one scenario and deterministic, respondent-level train/val/test sets.

    Files may use prepared names (profiles.csv/tasks.json/responses.csv) or the
    original Nemotron names. Explicit file paths are relative to the caller's
    working directory; default data paths are relative to this module.

    Without split_path, rank only respondents with complete responses by the
    original non-graph UUID hash; counts select prefixes of that ranking.
    train_size=None uses every remaining respondent after val_size/test_size.
    With split_path, reuse its UUID groups and source hashes; size arguments are
    ignored. Arrays are read-only; copy them before masking/online updates.

    All source rows are validated, including those outside the selected split.
    On the full 400k panel the temporary int8 response matrix is about 22 MB;
    only selected split labels are converted to int64 for model use.
    """
    scenario = scenario.lower()
    if scenario not in ("mnl", "mmnl"):
        raise ValueError("scenario must be 'mnl' or 'mmnl'")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if split_path is None:
        if (any(type(size) is not int or size < 0 for size in (val_size, test_size))
                or (train_size is not None and (type(train_size) is not int or train_size < 0))):
            raise ValueError("Split sizes must be nonnegative integers")
    directory = Path(data_dir).expanduser().resolve()
    paths = {
        "profiles.csv": _source_path(directory, profiles_path, ("profiles.csv", "nemotron_mapped.csv")),
        "tasks.json": _source_path(directory, tasks_path, ("tasks.json", "sp_tasks.json")),
        "responses.csv": _source_path(directory, responses_path, ("responses.csv", "synthetic_responses_full.csv")),
    }
    fingerprints = {name: _fingerprint(path) for name, path in paths.items()}
    manifest = None
    if split_path is not None:
        manifest = json.loads(Path(split_path).expanduser().read_text(encoding="utf-8-sig"))
        if manifest.get("schema_version") != 1 or manifest.get("fingerprints") != fingerprints:
            raise ValueError("Split manifest schema or source file fingerprints do not match")
        seed = manifest.get("seed", manifest.get("protocol", {}).get("seed", seed))
        if type(seed) is not int:
            raise ValueError("Split manifest seed must be an integer")
    uuids, profiles = _load_profiles(paths["profiles.csv"])
    task_ids, features, contexts, blocks = _load_tasks(paths["tasks.json"])
    choices, available, rows = _load_responses(paths["responses.csv"], uuids, task_ids,
                                               contexts, blocks, scenario)
    available_ids = {uuids[i] for i in available}
    if manifest is None:
        if train_size is None:
            train_size = len(available) - val_size - test_size
        sizes = (train_size, val_size, test_size)
        if any(type(size) is not int or size < 0 for size in sizes):
            raise ValueError("Split sizes must be nonnegative integers")
        if not sum(sizes) or sum(sizes) > len(available):
            raise ValueError(f"Requested {sum(sizes)} respondents, but responses contain {len(available)}. "
                             "Change split sizes or use synthetic_responses_full.csv.")
        def rank(uuid: str) -> tuple[str, str]:
            value = json.dumps([seed, "split", uuid], ensure_ascii=True, separators=(",", ":"))
            return hashlib.sha256(value.encode()).hexdigest(), uuid
        ordered = sorted(available_ids, key=rank)
        a, b, c = train_size, train_size + val_size, sum(sizes)
        groups = dict(zip(SPLIT_NAMES, (ordered[:a], ordered[a:b], ordered[b:c])))
    else:
        groups = manifest.get("uuids")
        if (not isinstance(groups, dict) or set(groups) != set(SPLIT_NAMES)
                or any(not isinstance(group, list) for group in groups.values())):
            raise ValueError("Split must contain train, validation and test UUID lists")
        combined = [uuid for name in SPLIT_NAMES for uuid in groups[name]]
        if (not combined or any(not isinstance(uuid, str) or not uuid for uuid in combined)
                or len(combined) != len(set(combined))):
            raise ValueError("Split UUIDs must be nonempty, unique and disjoint")
        if set(combined) - available_ids:
            raise ValueError("Split UUIDs are missing profiles or complete responses")
    user_index = {uuid: index for index, uuid in enumerate(uuids)}
    splits = {}
    for name in SPLIT_NAMES:
        ids = tuple(groups[name])
        index = np.array([user_index[uuid] for uuid in ids], dtype=np.int64)
        splits[name] = SplitData(ids, _readonly(profiles[index]),
                                 _readonly(choices[index].astype(np.int64)))
    return SurveyData(scenario, splits["train"], splits["validation"], splits["test"],
                      task_ids, _readonly(features), _readonly(contexts), _readonly(blocks),
                      len(available), rows, seed, fingerprints)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--scenario", choices=("mnl", "mmnl"), default="mmnl")
    parser.add_argument("--responses", type=Path, help="Override the response CSV path")
    parser.add_argument("--train-size", type=int, default=180)
    parser.add_argument("--val-size", type=int, default=60)
    parser.add_argument("--test-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--split", type=Path, help="Reuse an existing split manifest")
    parser.add_argument("--save-split", type=Path, help="Write a new split manifest")
    args = parser.parse_args()
    data = load_data(args.data_dir, scenario=args.scenario, train_size=args.train_size,
                     val_size=args.val_size, test_size=args.test_size, seed=args.seed,
                     split_path=args.split, responses_path=args.responses)
    if args.save_split:
        data.save_split(args.save_split)
    print(json.dumps(data.summary(), indent=2))


if __name__ == "__main__":
    main()
