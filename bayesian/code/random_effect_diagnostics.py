"""Training-data-only diagnostics for candidate individual random-effect columns.

These diagnostics describe the *design*, not evidence of actual heterogeneity.
Do not use outcome data, the response-generator parameters or held-out IDs.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np
from choice_model import RANDOM_FEATURE_CANDIDATES, build_random_matrix

@dataclass(frozen=True)
class FeatureDiagnostic:
    feature: str
    n_tasks: int
    variation_n: int
    variation_fraction: float
    active_alternative_fraction: float
    mean_alternative_range: float


def feature_diagnostics(survey, respondent_ids: Sequence[str], features: Sequence[str]):
    """Compute survey-design variation for selected training respondents only.

    A random-effect column has no immediate choice information for a task if
    it takes the same value for every alternative in that choice set.
    """
    if len(set(respondent_ids)) != len(respondent_ids) or not respondent_ids:
        raise ValueError('respondent_ids must be nonempty and distinct')
    if not features or len(set(features)) != len(features):
        raise ValueError('features must be nonempty and distinct')
    if any(name not in RANDOM_FEATURE_CANDIDATES for name in features):
        raise ValueError('unknown random effect feature')
    index = {uid: i for i, uid in enumerate(survey.respondent_ids)}
    unknown = sorted(set(respondent_ids) - set(index))
    if unknown:
        raise ValueError(f'unknown respondent IDs: {unknown[:5]}')
    count = len(respondent_ids) * 9
    variations = np.zeros(len(features),dtype=int)
    active = np.zeros(len(features),dtype=float)
    average_range = np.zeros(len(features),dtype=float)
    for uid in respondent_ids:
        i = index[uid]
        for task in survey.tasks[i]:
            z=build_random_matrix(task, survey.persons[i], features) # (4,D)
            ranges=np.ptp(z,axis=0)
            variations += (ranges > 1e-12)
            active += np.count_nonzero(z,axis=0)/4.0
            average_range += ranges
    return [FeatureDiagnostic(name,count,int(variations[j]),
              float(variations[j]/count),float(active[j]/count),
              float(average_range[j]/count))
            for j,name in enumerate(features)]
