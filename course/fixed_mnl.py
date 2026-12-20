"""Fit the Fixed MNL curves from the grouped synthetic choice bank."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from course.prepare import rows
from evaluation.Response_Generator_Handoff import response_generator as design
from evaluation.parameter_recovery_20261121 import fit_recovery as common
import verify_metrics as metrics

BANK = Path(__file__).resolve().parents[1] / "datasets/fixed_mnl"
TERMS = tuple(name for name in design.FEATURES if name not in common.EXCLUDED)
ROUNDS = range(1, 11)


def inputs(folder):
    profiles = {r["stratum"]: {key: int(r[key]) for key in design.PERSON_FIELDS}
                for r in rows(folder / "strata.csv")}
    if len(profiles) != 20 or len({tuple(p.values()) for p in profiles.values()}) != 20:
        raise ValueError("Expected 20 distinct design strata")
    catalog = defaultdict(dict)
    for r in rows(common.HANDOFF / "task_catalog.csv"):
        catalog[r["context"], r["task_id"]][r["alternative"]] = {
            key: int(r[key]) for key in design.ATTRIBUTES}
    order = {(r["context"], r["task_id"]): int(r["question_order"])
             for r in rows(common.HANDOFF / "fixed_task_order.csv")}
    indices = [design.FEATURES.index(name) for name in TERMS]
    excluded = [design.FEATURES.index(name) for name in common.EXCLUDED]
    x, counts, position = [], [], []
    for context in ("transfer", "layover", "stopover"):
        choices = {}
        for row in rows(folder / f"{context}.csv"):
            key = int(row["round"]), row["task"], row["stratum"]
            values = [int(row[a]) for a in design.ALTERNATIVES]
            if key in choices or min(values) < 0:
                raise ValueError(f"Invalid counts in {context}: {key}")
            choices[key] = values
        tasks = sorted(task for c, task in catalog if c == context)
        if len(tasks) != 18 or len(choices) != len(ROUNDS)*len(tasks)*len(profiles):
            raise ValueError(f"Incomplete task bank for {context}")
        if sorted(n for (c, _), n in order.items() if c == context) != list(range(1, 10)):
            raise ValueError(f"Invalid Fixed order for {context}")
        for task in tasks:
            if any(sum(sum(choices[rep, task, s]) for s in profiles) != 500 for rep in ROUNDS):
                raise ValueError(f"Invalid sample size for {task}")
            if (context, task) not in order:
                continue
            alts = [catalog[context, task][a] for a in design.ALTERNATIVES]
            for s, person in profiles.items():
                features = design._features(alts, context, person)
                if features[:, excluded].any():
                    raise ValueError("Unsupported interaction in the study population")
                x.append(features[:, indices])
                counts.append([choices[rep, task, s] for rep in ROUNDS])
                position.append(order[context, task])
    return np.asarray(x), np.asarray(counts).transpose(1, 0, 2), np.asarray(position)


class GroupedMNL(common.Survey):
    """Supply the exact counts and design matrix used by Survey.mnl, without panels."""

    def __init__(self, x, counts):
        self.g, _, self.k = x.shape
        self.x_matrix = np.ascontiguousarray(x.reshape(-1, self.k))
        self.counts = counts
        self.size = int(counts.sum())


def fit(budgets, folder=BANK):
    x, counts, position = inputs(folder)
    estimates = {}
    for k in budgets:
        if k not in range(3, 10):
            raise ValueError("Choose a budget from 3 to 9")
        include = position <= k
        design_k = x[include]
        contrasts = (design_k[:, :3] - design_k[:, 3:]).reshape(-1, len(TERMS))
        if np.linalg.matrix_rank(contrasts) != len(TERMS):
            raise ValueError("Rank-deficient study design")
        scale = np.clip(1 / np.sqrt(np.maximum((design_k**2).mean(axis=(0, 1)), .01)), 1, 6)
        for rep, by_group in zip(ROUNDS, counts, strict=True):
            survey = GroupedMNL(design_k, by_group[include])
            if survey.size != 1500*k:
                raise ValueError("Incorrect observation count")
            estimates[k, rep], _ = common.optimize(survey.mnl, np.zeros(len(TERMS)), scale, 0)
    return estimates


def score(estimates, folder=BANK):
    # Scoring is the only step that reads the calibration targets.
    truth = list(rows(folder / "mnl_truth.csv"))
    if tuple(r["term"] for r in truth) != TERMS:
        raise ValueError("Calibration terms differ from the fitted model")
    target = np.array([float(r["generating_value"]) for r in truth])
    records = (dict(generator="mnl", family="mean", method="fixed", replicate=rep,
                    budget=k, coefficient=term, error=error)
               for (k, rep), beta in estimates.items()
               for term, error in zip(TERMS, beta-target, strict=True))
    return metrics.calculate(records)[0]


def report(budgets):
    curves = score(fit(budgets))
    print("Fixed MNL | coefficient means | 10 rounds of 1,500 synthetic respondents")
    print("K   mean absolute bias   pooled RMSE")
    for (_, _, k), row in curves.items():
        print(f"{k}   {row['mean_abs_coefficient_bias']:18.9f}   {row['pooled_rmse']:11.9f}")
