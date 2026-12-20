"""Common final MNL / five-independent-Normal panel-MMNL estimators.

All policies use this same estimator. Panels include initial AND subsequent
responses. Integration is outside the product over a person's responses.
No fitting result or generator truth is supplied to a survey selector.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import qr
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

ROOT = Path(__file__).resolve().parents[1]
BAYES_SOURCE = ROOT / "Bayesian_Adaptive_Design" / "Bayesian_Adaptive_Design"
if str(BAYES_SOURCE) not in sys.path:
    sys.path.insert(0, str(BAYES_SOURCE))
from choice_model import FEATURE_NAMES, build_fixed_matrix, build_random_matrix
from population_fit import objective_and_gradient as panel_objective

RANDOM_NAMES = ("NONE_ASC", "WIFI_H", "CTSA_A", "PERF_F", "MSA_F")


def stable_seed(seed: int, *parts) -> int:
    text = "|".join(map(str, (seed, *parts)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def normal_draws(uuids, draws: int, dimensions: int, seed: int) -> np.ndarray:
    """UUID-keyed antithetic CRNs, shared across methods and survey lengths."""
    if draws < 4 or draws % 2:
        raise ValueError("Use an even number of integration draws >= 4")
    result = []
    for uuid in uuids:
        half = np.random.default_rng(stable_seed(seed, uuid)).normal(size=(draws // 2, dimensions))
        result.append(np.concatenate((half, -half)))
    return np.asarray(result)


@dataclass(frozen=True)
class Identification:
    active: np.ndarray
    transform: np.ndarray  # active-basis true beta = transform @ original beta
    rank: int

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(FEATURE_NAMES[i] for i in self.active)


def identify_mean_parameters(x: np.ndarray) -> Identification:
    """Use PUBLIC potential task designs; never choices, to fix one common basis."""
    contrasts = (x[..., :3, :] - x[..., 3:4, :]).reshape(-1, x.shape[-1])
    _, r, pivots = qr(contrasts, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r))
    tolerance = max(contrasts.shape) * np.finfo(float).eps * max(diag.max(initial=0), 1)
    rank = int((diag > tolerance).sum())
    if not rank:
        raise ValueError("No identifiable mean utility contrasts")
    active = np.sort(pivots[:rank])
    transform = np.linalg.lstsq(contrasts[:, active], contrasts, rcond=None)[0]
    if not np.allclose(contrasts[:, active] @ transform, contrasts, atol=1e-8, rtol=1e-8):
        raise ValueError("Cannot project generator coding onto the estimable basis")
    return Identification(active, transform, rank)


def panel_arrays(samples, question_lists, choices, tasks, random_names=RANDOM_NAMES):
    """One row per PERSON, with all that person's selected questions together."""
    if not samples or len(samples) != len(question_lists) or len(samples) != len(choices):
        raise ValueError("Need aligned nonempty respondent panels")
    lengths = {len(q) for q in question_lists}
    if len(lengths) != 1 or not next(iter(lengths)):
        raise ValueError("Panels must have the same nonzero question count")
    x, z, y, uuids = [], [], [], []
    for sample, questions, answers in zip(samples, question_lists, choices):
        if len(set(questions)) != len(questions) or len(answers) != len(questions):
            raise ValueError("Duplicate questions or misaligned panel choices")
        if any(tasks[q]["context"] != sample["context"] for q in questions):
            raise ValueError("A person's panel cannot include another context")
        person = sample["person"]
        x.append([build_fixed_matrix(tasks[q], person) for q in questions])
        z.append([build_random_matrix(tasks[q], person, random_names) for q in questions])
        y.append(answers)
        uuids.append(sample["uuid"])
    labels = np.asarray(y, dtype=int)
    if np.any((labels < 0) | (labels > 3)):
        raise ValueError("Choices must be integers 0..3")
    return np.asarray(x), np.asarray(z), labels, tuple(uuids)


def mnl_objective(beta, x, y, l2=0.0):
    utility = x @ beta
    p = softmax(utility, axis=-1)
    loss = np.sum(logsumexp(utility, axis=-1) - np.take_along_axis(utility, y[..., None], -1)[..., 0])
    residual = p.copy()
    np.put_along_axis(residual, y[..., None], np.take_along_axis(residual, y[..., None], -1) - 1, -1)
    gradient = np.einsum("nqa,nqak->k", residual, x, optimize=True)
    penalty = x.shape[0] * l2
    return float(loss + .5 * penalty * (beta @ beta)), gradient + penalty * beta


def fit_choice_model(x, z, y, uuids, basis: Identification, *, scenario="mnl",
                     draws=64, seed=2026, max_iter=400, l2=1e-6,
                     random_names=RANDOM_NAMES) -> dict:
    """Same settings for all policies; retain nonconvergence, timing and boundaries.

    Mean coefficients are estimated only in the shared public-design basis.
    Fixed zero placeholders for unsupported columns are NEVER reported as
    recovered coefficients. MMNL SD estimates retain the specified random names.
    """
    started = time.perf_counter()
    xa = x[..., basis.active]
    contrasts = (xa[..., :3, :] - xa[..., 3:4, :]).reshape(-1, basis.rank)
    if np.linalg.matrix_rank(contrasts) < basis.rank:
        return {"converged": False, "message": "selected design is rank-deficient in the common basis",
                "mean": None, "sd": None, "seconds": time.perf_counter() - started,
                "active_features": list(basis.names), "n_respondents": len(uuids),
                "n_observations": int(y.size), "iterations": 0}
    if scenario not in ("mnl", "mmnl"):
        raise ValueError("Unknown generator scenario")
    k = basis.rank
    mnl = minimize(mnl_objective, np.zeros(k), args=(xa, y, l2), jac=True,
                   method="L-BFGS-B", options={"maxiter": max_iter, "ftol": 1e-11, "gtol": 1e-6})
    if scenario == "mnl":
        result = mnl
        beta = result.x
        sd = np.empty(0)
        log_likelihood = -mnl_objective(beta, xa, y, 0)[0]
        boundary = []
    else:
        eps = normal_draws(uuids, draws, z.shape[-1], seed)
        prior_sd = np.inf if l2 == 0 else 1 / np.sqrt(len(uuids) * l2)
        def objective(params):
            return panel_objective(params, xa, z, y, eps,
                                   beta_prior_sd=prior_sd, logstd_prior_sd=np.inf)
        initial = np.r_[mnl.x, np.full(z.shape[-1], np.log(.5))]
        bounds = [(None, None)] * k + [(-8., 4.)] * z.shape[-1]
        result = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": max_iter, "ftol": 1e-10, "gtol": 1e-5})
        beta, sd = result.x[:k], np.exp(result.x[k:])
        raw, _ = panel_objective(result.x, xa, z, y, eps,
                                 beta_prior_sd=np.inf, logstd_prior_sd=np.inf)
        log_likelihood = -raw
        boundary = [name for name, value in zip(random_names, result.x[k:])
                    if value <= -7.99 or value >= 3.99]
    full_beta = np.zeros(len(FEATURE_NAMES))
    full_beta[basis.active] = beta
    finite = bool(np.isfinite(result.x).all() and np.isfinite(result.fun))
    return {"converged": bool(result.success and finite), "message": str(result.message),
            "mean": dict(zip(basis.names, map(float, beta))),
            "sd": dict(zip(random_names, map(float, sd))) if scenario == "mmnl" else {},
            "beta_for_prediction": full_beta.tolist(), "random_names": list(random_names) if scenario == "mmnl" else [],
            "active_features": list(basis.names), "rank": k,
            "n_respondents": len(uuids), "n_observations": int(y.size),
            "log_likelihood": float(log_likelihood), "iterations": int(result.nit),
            "gradient_inf_norm": float(np.max(np.abs(result.jac))),
            "sd_boundaries": boundary, "draws": draws if scenario == "mmnl" else 0,
            "seed": seed, "l2": l2, "seconds": time.perf_counter() - started}


def population_probabilities(fit: dict, x, z, uuids, *, draws=256, seed=926):
    """Population marginal probabilities, not predictions using latent true tastes."""
    beta = np.asarray(fit["beta_for_prediction"])
    fixed = x @ beta
    if not fit["sd"]:
        return softmax(fixed, axis=-1)
    std = np.asarray([fit["sd"][name] for name in fit["random_names"]])
    eps = normal_draws(uuids, draws, len(std), seed)
    utilities = fixed[:, None] + np.einsum("nqad,nrd->nrqa", z, eps * std, optimize=True)
    return softmax(utilities, axis=-1).mean(axis=1)


def summarize_errors(errors: np.ndarray) -> dict:
    """Repeat-level bias/RMSE, repeat SD, and conditional simulation MC errors."""
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 1 or not len(errors) or not np.isfinite(errors).all():
        raise ValueError("Need finite replicate errors")
    n = len(errors)
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    sd = float(np.std(errors, ddof=1)) if n > 1 else None
    return {"n_repeats": n, "bias": float(errors.mean()), "rmse": rmse,
            "repeat_sd": sd, "bias_mcse": sd / np.sqrt(n) if n > 1 else None,
            "rmse_mcse": (float(np.std(errors ** 2, ddof=1)) / np.sqrt(n) / (2 * rmse)
                          if n > 1 and rmse else (0.0 if n > 1 else None))}


def summarize_error_matrix(errors: np.ndarray) -> dict:
    """Slide-table metrics for a complete repeats x coefficients error matrix.

    Pooled RMSE is sqrt(sum(error**2)/(repeats*coefficients)). Averaging the
    coefficient-wise RMSEs gives a different metric and is retained explicitly
    only for compatibility with earlier reports. Repeats, rather than individual
    coefficients, are the independent units for the Monte Carlo standard error.
    """
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 2 or not all(errors.shape) or not np.isfinite(errors).all():
        raise ValueError("Need a nonempty finite repeats-by-coefficients error matrix")
    repeats, coefficients = errors.shape
    repeat_mse = np.mean(errors ** 2, axis=1)
    mse = float(repeat_mse.mean())
    rmse = float(np.sqrt(mse))
    mse_mcse = float(repeat_mse.std(ddof=1) / np.sqrt(repeats)) if repeats > 1 else None
    return {"n_repeats": repeats, "n_coefficients": coefficients,
            "mean_absolute_bias": float(np.abs(errors.mean(axis=0)).mean()),
            "sum_squared_error": float(np.square(errors).sum()),
            "mean_squared_error": mse, "pooled_rmse": rmse,
            "mean_coefficient_rmse": float(np.sqrt(np.square(errors).mean(axis=0)).mean()),
            "per_repeat_mean_squared_error": repeat_mse.tolist(), "mse_mcse": mse_mcse,
            "pooled_rmse_mcse": (mse_mcse / (2 * rmse) if rmse else 0.) if repeats > 1 else None}
