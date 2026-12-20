"""Panel simulated likelihood with draws in contiguous columns for efficient sparse products."""

import numpy as np
from scipy.special import logsumexp


def panel_objective(survey, theta, draws):
    fixed = (survey.x_matrix @ theta[:survey.k]).reshape(survey.g, 4, 1)
    sd = theta[survey.k:]
    batch_size = 128
    starts = range(0, len(draws), batch_size)
    conditional = np.empty((survey.n, len(draws)))
    probabilities = []
    for start in starts:
        stop = min(start + batch_size, len(draws))
        tastes = np.ascontiguousarray((draws[start:stop] * sd).T)
        utility = (survey.r_matrix @ tastes).reshape(survey.g, 4, -1)
        utility += fixed
        a, b, c, d = (utility[:, index, :] for index in range(4))
        maximum = np.maximum(np.maximum(a, b), np.maximum(c, d))
        utility -= maximum[:, None, :]
        prob = np.exp(utility)
        a, b, c, d = (prob[:, index, :] for index in range(4))
        denominator = a + b + c + d
        utility -= np.log(denominator)[:, None, :]
        prob /= denominator[:, None, :]
        conditional[:, start:stop] = survey.choices_by_respondent @ utility.reshape(4 * survey.g, -1)
        probabilities.append(prob)

    marginal = logsumexp(conditional, axis=1)
    conditional -= marginal[:, None]
    np.exp(conditional, out=conditional)
    mean_score = np.zeros(4 * survey.g)
    sd_score = np.zeros_like(sd)
    for start, prob in zip(starts, probabilities, strict=True):
        stop = start + prob.shape[-1]
        weights = np.ascontiguousarray(conditional[:, start:stop])
        residual = (survey.respondents_by_choice @ weights).reshape(prob.shape)
        a, b, c, d = (residual[:, index, :] for index in range(4))
        counts = a + b + c + d
        prob *= counts[:, None, :]
        residual -= prob
        residual = residual.reshape(4 * survey.g, -1)
        mean_score += residual.sum(axis=1)
        sd_score += ((survey.r_matrix.T @ residual) * draws[start:stop].T).sum(axis=1)
    loss = (np.log(len(draws)) - marginal.mean()) / survey.t
    return float(loss), -np.r_[mean_score @ survey.x_matrix, sd_score] / survey.size
