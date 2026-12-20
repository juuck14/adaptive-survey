"""Expected information gain (EIG) for Bayesian adaptive stated-preference tasks.

The score is mutual information I(delta; Y_q | revealed choices):
  H[sum_s w_s p(Y_q | delta_s)] - sum_s w_s H[p(Y_q | delta_s)].

Only candidate task attributes, *known* respondent features, externally supplied
fixed coefficients, and the posterior built from revealed choices are used.
This module NEVER reads observed or held-out choices from a response CSV.

EIG is measured in nats, not accuracy or raw predictive entropy.
"""
from __future__ import annotations
from typing import Mapping, Iterable, Sequence, Optional, Tuple, List
import numpy as np
from choice_model import ALTERNATIVES, task_context
from particle_posterior import ParticlePosterior


def expected_information_gain(
    posterior: ParticlePosterior,
    task: Mapping,
    person: Mapping,
    fixed_beta: np.ndarray,
    random_names: Sequence[str],
) -> float:
    """Estimate I(delta; Y_q | D) using the current weighted particles.

    Returns a nonnegative scalar (nats), up to numerical round-off.
    Never modifies the posterior. For the discrete particle approximation this
    computes the mutual information exactly, conditional on the particles.
    """
    logp = posterior.choice_log_probabilities(task, person, fixed_beta, random_names)
    p = np.exp(logp)  # (S, 4)
    w = posterior.weights
    predictive = w @ p  # (4,)
    if not np.isfinite(predictive).all() or not np.isclose(predictive.sum(), 1, atol=1e-10):
        raise ValueError("Invalid posterior predictive probabilities")

    positive = predictive > 0
    predictive_entropy = float(-np.sum(predictive[positive] * np.log(predictive[positive])))
    particle_entropies = -np.sum(p * logp, axis=1)
    expected_conditional_entropy = float(w @ particle_entropies)
    score = predictive_entropy - expected_conditional_entropy
    # A tiny negative can appear from round-off when all particles predict identically.
    if score < -1e-9:
        raise ArithmeticError(f"EIG unexpectedly negative: {score}")
    return float(max(0.0, score))


def rank_candidates(
    posterior: ParticlePosterior,
    tasks: Iterable[Mapping],
    person: Mapping,
    fixed_beta: np.ndarray,
    random_names: Sequence[str],
    *,
    asked_task_ids: Iterable[str] = (),
    heldout_task_ids: Iterable[str] = (),
    context: Optional[str] = None,
) -> List[Tuple[str, float]]:
    """Rank valid *unasked, non-heldout* tasks by descending EIG.

    `context` restricts the pool to one travel situation, normally 18 tasks.
    Task IDs break exact ties lexicographically, independent of input order.
    Returned scores cannot read or reveal any task's choice answer.
    """
    if context is not None and context not in {"transfer", "layover", "stopover"}:
        raise ValueError("context must be transfer/layover/stopover or None")
    asked = set(asked_task_ids)
    heldout = set(heldout_task_ids)
    task_list = list(tasks)
    ids = []
    for task in task_list:
        if not isinstance(task, Mapping) or not isinstance(task.get("task_id"), str) or not task["task_id"]:
            raise ValueError("Every task must have a non-empty task_id string")
        ids.append(task["task_id"])
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate task_id values in candidate pool")

    results = []
    for task in task_list:
        tid = task["task_id"]
        if tid in asked or tid in heldout:
            continue
        if context is not None and task_context(task) != context:
            continue
        score = expected_information_gain(posterior, task, person, fixed_beta, random_names)
        results.append((tid, score))
    results.sort(key=lambda item: (-item[1], item[0]))
    return results


def select_next_task(
    posterior: ParticlePosterior,
    tasks: Iterable[Mapping],
    person: Mapping,
    fixed_beta: np.ndarray,
    random_names: Sequence[str],
    *,
    asked_task_ids: Iterable[str] = (),
    heldout_task_ids: Iterable[str] = (),
    context: Optional[str] = None,
) -> Tuple[str, float]:
    """Return (task_id, EIG_nats) for the best eligible question.

    Raises ValueError when no candidates remain (rather than silently reasking).
    """
    ranked = rank_candidates(
        posterior, tasks, person, fixed_beta, random_names,
        asked_task_ids=asked_task_ids,
        heldout_task_ids=heldout_task_ids,
        context=context,
    )
    if not ranked:
        raise ValueError("No eligible unasked, non-heldout tasks remain")
    return ranked[0]
