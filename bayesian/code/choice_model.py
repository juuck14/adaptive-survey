"""Independent choice likelihood for Bayesian adaptive SP surveys.

This module defines survey feature coding and choice probabilities only.
No parameters are loaded from Response_Generator_Handoff or any other fitted
model. Coefficients and future individual random effects must be supplied by
an estimator or a deliberately chosen test fixture.
"""
from typing import Mapping, Optional, Sequence
import numpy as np

ALTERNATIVES = ("A", "B", "C", "NONE")
ATTRIBUTES = (
    "DNS_B", "DNS_A", "MSA_P", "MSA_F", "WIFI_B", "WIFI_H",
    "PERF_A", "PERF_F", "ENG_B", "ENG_F", "ENV_2", "ENV_3", "CTSA_A",
)
PERSON_FIELDS = (
    "GEN_Z", "GEND_F", "GEND_O", "GEND_PNO",
    "EDU_1", "EDU_2", "EDU_3", "EDU_5", "EDU_6",
)
GENDER_FIELDS = ("GEND_F", "GEND_O", "GEND_PNO")
EDUCATION_FIELDS = ("EDU_1", "EDU_2", "EDU_3", "EDU_5", "EDU_6")
PAIRED_ATTRIBUTES = (
    ("DNS_B", "DNS_A"), ("MSA_P", "MSA_F"),
    ("WIFI_B", "WIFI_H"), ("PERF_A", "PERF_F"),
    ("ENG_B", "ENG_F"), ("ENV_2", "ENV_3"),
)

# All shared SP specification columns. These NAMES and binary CODING are
# inherited from the survey; their fitted numerical coefficients are NOT.
FEATURE_NAMES = (
    ("ASC_A", "ASC_B", "ASC_C") + ATTRIBUTES +
    ("NONE_LAYOVER", "NONE_STOPOVER") +
    ("MSA_PxGENZ", "MSA_FxGENZ", "MSA_PxGENDf", "MSA_FxGENDf",
     "MSA_PxGENDunmapped", "MSA_FxGENDunmapped") +
    tuple(
        f"{attr}x{edu}"
        for edu in EDUCATION_FIELDS
        for attr in ("ENV_2", "ENV_3")
    )
)
FEATURE_INDEX = {name: j for j, name in enumerate(FEATURE_NAMES)}
# NONE_ASC is separately available as a potential *random* coefficient.
# Which coefficients are random should be chosen from human training data.
RANDOM_FEATURE_CANDIDATES = ("NONE_ASC",) + FEATURE_NAMES
CONTEXT_BY_BLOCK = {
    1: "transfer", 2: "transfer",
    3: "layover", 4: "layover",
    5: "stopover", 6: "stopover",
}
TIME_BY_CONTEXT = {"transfer": "2H", "layover": "12H", "stopover": "24H"}


def _is_binary(value):
    return isinstance(value, (int, float, bool, np.integer, np.floating, np.bool_)) and value in (0, 1)


def task_context(task: Mapping) -> str:
    """Use the survey block's context, not an inferred persona travel type."""
    try:
        block = int(task["block"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("task must contain a valid block number") from exc
    if block not in CONTEXT_BY_BLOCK:
        raise ValueError("task block must be from 1 to 6")
    context = CONTEXT_BY_BLOCK[block]
    if "time_code" in task and str(task["time_code"]) != TIME_BY_CONTEXT[context]:
        raise ValueError("task time_code disagrees with its block context")
    return context


def _validate(task: Mapping, person: Mapping) -> Sequence[Mapping]:
    if not isinstance(task, Mapping) or "alternatives" not in task:
        raise ValueError("task must have an alternatives list")
    alternatives = task["alternatives"]
    if not isinstance(alternatives, (list, tuple)) or len(alternatives) != 4:
        raise ValueError("alternatives must be four entries [A, B, C, NONE]")
    if not isinstance(person, Mapping) or any(
        name not in person or not _is_binary(person[name])
        for name in PERSON_FIELDS
    ):
        raise ValueError("person must contain nine binary demographic columns")
    if sum(person[name] for name in GENDER_FIELDS) > 1 or sum(
        person[name] for name in EDUCATION_FIELDS
    ) > 1:
        raise ValueError("gender and education dummies must be mutually exclusive")
    for option in alternatives[:3]:
        if not isinstance(option, Mapping) or set(option) != set(ATTRIBUTES):
            raise ValueError("A/B/C each require exactly the 13 SP attributes")
        if any(not _is_binary(option[name]) for name in ATTRIBUTES):
            raise ValueError("SP attributes must be binary")
        if any(option[a] + option[b] > 1 for a, b in PAIRED_ATTRIBUTES):
            raise ValueError("two nonreference levels cannot be active together")
    none = alternatives[3]
    if not isinstance(none, Mapping) or any(
        name not in ATTRIBUTES or not _is_binary(value) or value != 0
        for name, value in none.items()
    ):
        raise ValueError("NONE must be {} or a dictionary of zero SP attributes")
    task_context(task)
    return alternatives


def build_fixed_matrix(task: Mapping, person: Mapping) -> np.ndarray:
    """Construct X with shape (4, 34) for A/B/C/NONE; no fitted parameters."""
    alternatives = _validate(task, person)
    context = task_context(task)
    x = np.zeros((len(ALTERNATIVES), len(FEATURE_NAMES)), dtype=float)

    for row, (name, option) in enumerate(zip(ALTERNATIVES[:3], alternatives[:3])):
        x[row, FEATURE_INDEX[f"ASC_{name}"]] = 1.0
        for attr in ATTRIBUTES:
            x[row, FEATURE_INDEX[attr]] = float(option[attr])
        p, f = option["MSA_P"], option["MSA_F"]
        unmapped_gender = float(bool(person["GEND_O"] or person["GEND_PNO"]))
        interactions = {
            "MSA_PxGENZ": p * person["GEN_Z"],
            "MSA_FxGENZ": f * person["GEN_Z"],
            "MSA_PxGENDf": p * person["GEND_F"],
            "MSA_FxGENDf": f * person["GEND_F"],
            "MSA_PxGENDunmapped": p * unmapped_gender,
            "MSA_FxGENDunmapped": f * unmapped_gender,
        }
        for attr, value in interactions.items():
            x[row, FEATURE_INDEX[attr]] = float(value)
        for edu in EDUCATION_FIELDS:
            for attr in ("ENV_2", "ENV_3"):
                x[row, FEATURE_INDEX[f"{attr}x{edu}"]] = float(option[attr] * person[edu])

    x[3, FEATURE_INDEX["NONE_LAYOVER"]] = float(context == "layover")
    x[3, FEATURE_INDEX["NONE_STOPOVER"]] = float(context == "stopover")
    return x


def build_random_matrix(task: Mapping, person: Mapping, random_names: Sequence[str]) -> np.ndarray:
    """Construct Z (4, d), including optional NONE_ASC random intercept."""
    x = build_fixed_matrix(task, person)
    if len(set(random_names)) != len(random_names):
        raise ValueError("random feature names must be unique")
    if any(name not in RANDOM_FEATURE_CANDIDATES for name in random_names):
        raise ValueError("unknown random-effect feature name")
    cols = []
    for name in random_names:
        if name == "NONE_ASC":
            cols.append(np.array([0., 0., 0., 1.]))
        else:
            cols.append(x[:, FEATURE_INDEX[name]])
    return np.column_stack(cols) if cols else np.zeros((4, 0), dtype=float)


def softmax(utilities: np.ndarray) -> np.ndarray:
    u = np.asarray(utilities, dtype=float)
    if u.shape[-1] != 4 or not np.isfinite(u).all():
        raise ValueError("utilities must be finite with last dimension 4")
    centered = u - np.max(u, axis=-1, keepdims=True)
    p = np.exp(centered)
    return p / np.sum(p, axis=-1, keepdims=True)


def choice_probabilities(
    task: Mapping,
    person: Mapping,
    fixed_beta: np.ndarray,
    random_names: Sequence[str] = (),
    random_delta: Optional[np.ndarray] = None,
) -> np.ndarray:
    """p(A/B/C/NONE | fixed_beta, individual deviations).

    `fixed_beta` and `random_delta` must come from external estimates or toy
    values in tests; this function neither fits nor loads any coefficients.
    """
    x = build_fixed_matrix(task, person)
    beta = np.asarray(fixed_beta, dtype=float)
    if beta.shape != (len(FEATURE_NAMES),) or not np.isfinite(beta).all():
        raise ValueError(f"fixed_beta must be a finite vector of length {len(FEATURE_NAMES)}")
    utilities = x @ beta
    if random_delta is not None or len(random_names) > 0:
        z = build_random_matrix(task, person, random_names)
        if random_delta is None:
            raise ValueError("random_delta is required for nonempty random_names")
        delta = np.asarray(random_delta, dtype=float)
        if delta.shape != (len(random_names),) or not np.isfinite(delta).all():
            raise ValueError("random_delta has the wrong dimension or non-finite entries")
        utilities = utilities + z @ delta
    return softmax(utilities)


def log_choice_probability(
    task: Mapping, person: Mapping, fixed_beta: np.ndarray, observed_choice: str,
    random_names: Sequence[str] = (), random_delta: Optional[np.ndarray] = None,
) -> float:
    """Log-likelihood contribution for a single observed choice."""
    if observed_choice not in ALTERNATIVES:
        raise ValueError("observed_choice must be A, B, C, or NONE")
    p = choice_probabilities(task, person, fixed_beta, random_names, random_delta)
    return float(np.log(np.maximum(p[ALTERNATIVES.index(observed_choice)], np.finfo(float).tiny)))
