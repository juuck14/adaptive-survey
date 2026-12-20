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
    cfg = json.loads((ROOT / "gnn/run_settings.json").read_text(encoding="utf-8"))
    sizes = task_counts("task_catalog.csv")
    initial = task_counts("initial_tasks_main.csv")
    contexts = sorted(sizes)
    if set(sizes.values()) != {18} or set(initial.values()) != {3} or set(sizes) != set(initial):
        raise ValueError("Unexpected survey design")
    n = len(contexts)
    # These design settings are shared by the final Non-graph and GNN runs.
    # The selected epochs specify how far to replay the Non-graph sampler.
    if cfg["bootstrap_training"] or cfg["ensemble_size"] != 1 or cfg["budget"] != 9:
        raise ValueError("Expected the seed-2026 single-model study design")
    validation = np.random.default_rng(cfg["seed"] + 900001)
    indices = validation.permutation(cfg["val_size"] * n)[:cfg["validation_episodes"]]
    counts = Counter(contexts[i % n] for i in indices)
    if len(set(indices)) != cfg["validation_episodes"]:
        raise ValueError("Expected distinct validation episodes")
    print(f"Validation respondents: {len(set(indices // n))}")
    print(f"Validation episodes by context: {dict(counts)}")
    for scenario, epoch in (("mnl", 27), ("panel_mmnl", 116)):
        # Replay the RNG calls in training._sample_example. No profile or answer
        # affects the number of random draws. Contexts have identical task counts.
        rng = np.random.default_rng(cfg["seed"] + 10007)
        pairs = set()
        for _ in range(epoch * cfg["episodes_per_epoch"]):
            person = int(rng.integers(cfg["train_size"]))
            context = contexts[int(rng.integers(n))]
            pairs.add((person, context))
            length = int(rng.integers(cfg["budget"] + 1))
            extra = length - initial[context]
            if extra > 0:
                rng.choice(sizes[context] - initial[context], extra, replace=False)
            if length:
                rng.shuffle(list(range(length)))
        total = len({p for p, _ in pairs})
        print(f"{scenario} at epoch {epoch}: {total} training respondents, "
              f"{len(pairs)}/{cfg['train_size']*n} respondent-context pairs")


if __name__ == "__main__":
    replay()
