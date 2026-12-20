"""Stage 2 tests. Run with `python test_particle_posterior.py` (numpy only)."""
import numpy as np
from choice_model import FEATURE_NAMES, build_fixed_matrix
from particle_posterior import ParticlePosterior
from test_choice_model import example_person, example_task


def run():
    # An exact, hand-checkable Bayes update with two hypothetical particles.
    p = ParticlePosterior(np.array([[-1.0], [1.0]]))
    assert np.allclose(p.weights, [0.5, 0.5])
    p.update_log_likelihood(np.log([0.2, 0.8]))
    assert np.allclose(p.weights, [0.2, 0.8])
    assert np.isclose(p.weights.sum(), 1)
    p.update_log_likelihood(np.log([0.3, 0.1]))
    assert np.allclose(p.weights, [3/7, 4/7])
    assert p.n_observed == 2
    print("PASS: exact sequential Bayes updates and normalized weights")

    # Deterministic draws from a deliberately fictional prior.
    mu = np.zeros(2)
    cov = np.diag([1.0, 0.5])
    s1 = ParticlePosterior.from_gaussian(mu, cov, 1024, seed=2026)
    s2 = ParticlePosterior.from_gaussian(mu, cov, 1024, seed=2026)
    assert np.array_equal(s1.particles, s2.particles)
    assert np.allclose(s1.weights, 1 / 1024)
    assert np.isclose(s1.effective_sample_size, 1024)
    print("PASS: Gaussian prior simulation, 1,024 particles, stable seed")

    # Reuse the independent SP encoder; no generator coefficients.
    person, task = example_person(), example_task()
    beta = np.zeros(len(FEATURE_NAMES))
    p = ParticlePosterior(np.array([[-2.0], [2.0]]))
    logp = p.choice_log_probabilities(task, person, beta, ("WIFI_H",))
    assert logp.shape == (2, 4)
    assert np.allclose(np.exp(logp).sum(axis=1), 1.0)
    prior_mean = p.mean.copy()
    prior_predictive = p.predictive_probabilities(task, person, beta, ("WIFI_H",))
    assert prior_predictive.shape == (4,)
    assert np.isclose(prior_predictive.sum(), 1.0)
    likelihood_of_a = p.observe(task, person, beta, ("WIFI_H",), "A")
    assert np.isclose(likelihood_of_a, prior_predictive[0])
    assert p.n_observed == 1 and p.mean[0] > prior_mean[0]
    assert p.weights[1] > 0.9
    assert 1 <= p.effective_sample_size < 2
    print("PASS: observed SP choice shifts individual preference posterior")

    # The same process works for NONE, without an ad hoc NONE outcome model.
    p_none = ParticlePosterior(np.array([[-2.0], [2.0]]))
    p_none.observe(task, person, beta, ("NONE_ASC",), "NONE")
    assert p_none.weights[1] > 0.5
    assert np.isclose(p_none.predictive_probabilities(task, person, beta, ("NONE_ASC",)).sum(), 1)
    print("PASS: NONE alternative posterior update and predictive probabilities")
    print("NOTE: toy prior only; no human fitting, acquisition, or evaluation implemented")


if __name__ == "__main__":
    run()
