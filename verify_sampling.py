"""Replay Non-graph episode coverage with integer indices and no survey records."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def task_counts(name):
    tasks = defaultdict(set)
    with (ROOT / "configs/team_20261112" / name).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            tasks[row["context"]].add(row["task_id"])
    return {c: len(ids) for c, ids in tasks.items()}


def replay():
    log = json.loads((ROOT / "docs/SEED2026_RERUN_20261202.json").read_text(encoding="utf-8"))
    cohort = log["cohort_audit"]
    sizes = task_counts("task_catalog.csv")
    initial = task_counts("initial_tasks_main.csv")
    contexts = sorted(sizes)
    if set(sizes.values()) != {18} or set(initial.values()) != {3} or set(sizes) != set(initial):
        raise ValueError("Unexpected survey design")
    n = len(contexts)
    for scenario, run in log["training"].items():
        cfg = run["training_config"]
        if cfg["bootstrap_respondents"] or cfg["ensemble_size"] != 1:
            raise ValueError("This check assumes one network and the complete training pool")
        # The validation sampler sorts the Cartesian product by respondent then context.
        validation = np.random.default_rng(cfg["seed"] + 900001)
        indices = validation.permutation(cohort["validation"] * n)[:cfg["validation_episodes"]]
        counts = Counter(contexts[i % n] for i in indices)
        people = len(set(indices // n))
        if people != run["validation_bank_respondents"] or counts != run["validation_bank_context_counts"]:
            raise ValueError("Validation coverage differs from the training log")
        # Replay the RNG calls in training._sample_example. No profile or answer
        # affects the number of random draws. Contexts have identical task counts.
        rng = np.random.default_rng(cfg["seed"] + 10007)
        pairs = set()
        for _ in range(run["selected_epoch"] * cfg["episodes_per_epoch"]):
            person = int(rng.integers(cohort["train"]))
            context = contexts[int(rng.integers(n))]
            pairs.add((person, context))
            length = int(rng.integers(cfg["max_history"] + 1))
            extra = length - initial[context]
            if extra > 0:
                rng.choice(sizes[context] - initial[context], extra, replace=False)
            if length:
                rng.shuffle(list(range(length)))
        coverage = run["training_coverage"]
        total = len({p for p, _ in pairs})
        if (total != coverage["selected_checkpoint_respondents"] or
                len(pairs) != coverage["selected_checkpoint_respondent_context_pairs"]):
            raise ValueError(f"Training coverage differs for {scenario}")
        print(f"PASS  {scenario} at epoch {run['selected_epoch']}: {total} training respondents, "
              f"{len(pairs)}/{cohort['train']*n} pairs, {people} validation respondents")
    print(f"Validation episodes by context: {dict(counts)}")


if __name__ == "__main__":
    replay()
