"""Weighted particle posterior for *individual* preferences in an SP survey.

This module does not import the response generator, fitted MMNL coefficients,
or any human/synthetic outcome table. The Gaussian prior is supplied by the
caller; test fixtures use explicitly invented parameters. Each new respondent
must get a fresh ParticlePosterior object.
"""
from __future__ import annotations

from typing import Mapping, Sequence
import numpy as np
from choice_model import (
    ALTERNATIVES, FEATURE_NAMES, build_fixed_matrix, build_random_matrix,
)


class ParticlePosterior:
    """Weighted samples approximating p(personal random effects | observed answers)."""

    def __init__(self, particles: np.ndarray):
        p = np.asarray(particles, dtype=float)
        if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] < 1:
            raise ValueError("particles must have shape (n_particles>=2, n_random_effects>=1)")
        if not np.isfinite(p).all():
            raise ValueError("particle values must be finite")
        self.particles = p.copy()
        self.log_weights = np.full(p.shape[0], -np.log(p.shape[0]), dtype=float)
        self.n_observed = 0

    @classmethod
    def from_gaussian(
        cls, mean: np.ndarray, covariance: np.ndarray,
        n_particles: int = 1024, seed: int = 42,
    ) -> "ParticlePosterior":
        """Draw particles from a supplied, not hard-coded, Gaussian prior."""
        mu = np.asarray(mean, dtype=float)
        cov = np.asarray(covariance, dtype=float)
        if mu.ndim != 1 or mu.size < 1 or not np.isfinite(mu).all():
            raise ValueError("mean must be a finite vector")
        if cov.shape != (mu.size, mu.size) or not np.isfinite(cov).all():
            raise ValueError("covariance shape or values are invalid")
        if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-10):
            raise ValueError("covariance must be symmetric")
        if np.linalg.eigvalsh(cov).min() <= 0:
            raise ValueError("covariance must be positive definite")
        if not isinstance(n_particles, int) or n_particles < 2:
            raise ValueError("n_particles must be an integer >= 2")
        rng = np.random.default_rng(seed)
        return cls(rng.multivariate_normal(mu, cov, size=n_particles))

    @property
    def weights(self) -> np.ndarray:
        return np.exp(self.log_weights)

    @property
    def mean(self) -> np.ndarray:
        return self.weights @ self.particles

    @property
    def effective_sample_size(self) -> float:
        """ESS near 1 indicates weight degeneracy; no automatic resampling."""
        return float(1.0 / np.sum(self.weights ** 2))

    def update_log_likelihood(self, log_likelihood: np.ndarray) -> None:
        """Bayes update: w_s <- w_s * P(observed choice | theta_s)."""
        ll = np.asarray(log_likelihood, dtype=float)
        if ll.shape != (len(self.particles),) or np.any(np.isnan(ll)) or np.any(ll == np.inf):
            raise ValueError("log_likelihood must be a finite-or-minus-inf vector of particle length")
        new_lw = self.log_weights + ll
        log_norm = np.logaddexp.reduce(new_lw)
        if not np.isfinite(log_norm):
            raise ValueError("observed choice has zero likelihood under all particles")
        self.log_weights = new_lw - log_norm
        self.n_observed += 1

    def choice_log_probabilities(
        self, task: Mapping, person: Mapping, fixed_beta: np.ndarray,
        random_names: Sequence[str],
    ) -> np.ndarray:
        """Return (n_particles, 4) log p(A/B/C/NONE | theta_s).

        The fixed coefficients and the selection of random_names are NOT loaded
        from the generator. They are explicit inputs, to be fitted later on the
        human-training split.
        """
        names = tuple(random_names)
        if len(names) != self.particles.shape[1]:
            raise ValueError("one random feature name is needed for each particle coordinate")
        beta = np.asarray(fixed_beta, dtype=float)
        if beta.shape != (len(FEATURE_NAMES),) or not np.isfinite(beta).all():
            raise ValueError("fixed_beta has wrong shape or non-finite values")
        x = build_fixed_matrix(task, person)
        z = build_random_matrix(task, person, names)
        utilities = (x @ beta)[None, :] + self.particles @ z.T
        return utilities - np.logaddexp.reduce(utilities, axis=1, keepdims=True)

    def predictive_probabilities(
        self, task: Mapping, person: Mapping, fixed_beta: np.ndarray,
        random_names: Sequence[str],
    ) -> np.ndarray:
        """Posterior-predictive probabilities of the four alternatives."""
        log_p = self.choice_log_probabilities(task, person, fixed_beta, random_names)
        return self.weights @ np.exp(log_p)

    def observe(
        self, task: Mapping, person: Mapping, fixed_beta: np.ndarray,
        random_names: Sequence[str], observed_choice: str,
    ) -> float:
        """Observe ONE revealed choice; return its probability *before* update."""
        if observed_choice not in ALTERNATIVES:
            raise ValueError("choice must be A, B, C, or NONE")
        log_p = self.choice_log_probabilities(task, person, fixed_beta, random_names)
        j = ALTERNATIVES.index(observed_choice)
        pre_update_log_prob = np.logaddexp.reduce(self.log_weights + log_p[:, j])
        self.update_log_likelihood(log_p[:, j])
        return float(np.exp(pre_update_log_prob))
