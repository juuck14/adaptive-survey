"""Stage 3 EIG and question selection tests; numpy only.

Run `python test_acquisition.py`. All coefficients/priors are invented fixtures.
"""
import copy
import json
from pathlib import Path
import numpy as np
from acquisition import expected_information_gain, rank_candidates, select_next_task
from choice_model import ATTRIBUTES, FEATURE_NAMES
from particle_posterior import ParticlePosterior
from test_choice_model import example_person, example_task


def run():
    person, informative = example_person(), example_task()
    beta = np.zeros(len(FEATURE_NAMES))  # Not fitted MMNL/Generator coefficients.
    posterior = ParticlePosterior(np.array([[-2.0], [2.0]]))
    names = ("WIFI_H",)

    # Hand-computed mutual information of a two-point prior.
    logp = posterior.choice_log_probabilities(informative, person, beta, names)
    ps = np.exp(logp)
    pbar = (ps[0] + ps[1]) / 2
    direct = -np.sum(pbar * np.log(pbar)) + 0.5 * np.sum(ps[0] * logp[0]) + 0.5 * np.sum(ps[1] * logp[1])
    eig = expected_information_gain(posterior, informative, person, beta, names)
    assert np.isclose(eig, direct, rtol=1e-12, atol=1e-12)
    assert eig > 0 and posterior.n_observed == 0
    assert np.allclose(posterior.weights, [0.5, 0.5])  # Selection must not update posterior.
    print("PASS: EIG equals manually computed particle mutual information")

    # An uninformative task has the same choice probabilities under each particle.
    no_wifi = copy.deepcopy(informative)
    no_wifi["task_id"] = "B1_Q0"
    for option in no_wifi["alternatives"][:3]:
        option["WIFI_H"] = 0
    assert np.isclose(expected_information_gain(posterior, no_wifi, person, beta, names), 0, atol=1e-12)
    assert eig > expected_information_gain(posterior, no_wifi, person, beta, names)
    print("PASS: preference information distinguished from predictive entropy")

    # Weighted EIG must use current posterior weights, not original 0.5/0.5 weights.
    posterior.update_log_likelihood(np.log(np.array([0.1, 0.9])))
    assert np.allclose(posterior.weights, [0.1, 0.9])
    post_score = expected_information_gain(posterior, informative, person, beta, names)
    lp = posterior.choice_log_probabilities(informative, person, beta, names)
    probs = np.exp(lp)
    mixture = posterior.weights @ probs
    weighted_direct = -np.sum(mixture * np.log(mixture)) + np.sum(posterior.weights * np.sum(probs * lp, axis=1))
    assert np.isclose(post_score, weighted_direct, atol=1e-12)
    print("PASS: posterior-weighted EIG after an observed response")

    # Ranking must exclude asked questions, held-out questions and wrong contexts.
    other_context = copy.deepcopy(informative)
    other_context["block"], other_context["time_code"], other_context["task_id"] = 3, "12H", "B3_Q1"
    tasks = [no_wifi, informative, other_context]
    ranked = rank_candidates(posterior, tasks, person, beta, names, context="transfer")
    assert [tid for tid, _ in ranked] == ["B1_Q1", "B1_Q0"]
    assert select_next_task(posterior, tasks, person, beta, names, context="transfer")[0] == "B1_Q1"
    assert select_next_task(posterior, tasks, person, beta, names, context="transfer", asked_task_ids={"B1_Q1"})[0] == "B1_Q0"
    assert select_next_task(posterior, tasks, person, beta, names, context="transfer", heldout_task_ids={"B1_Q1"})[0] == "B1_Q0"
    try:
        select_next_task(posterior, tasks, person, beta, names, context="transfer", heldout_task_ids={"B1_Q1", "B1_Q0"})
    except ValueError as e:
        assert "No eligible" in str(e)
    else:
        raise AssertionError("Expected no-candidate error")
    try:
        rank_candidates(posterior, [informative, informative], person, beta, names)
    except ValueError as e:
        assert "Duplicate" in str(e)
    else:
        raise AssertionError("Duplicate task IDs must raise")
    print("PASS: filters asked/held-out/context tasks; guards empty and duplicate pools")

    # Real 54 task catalog is optional, based on sibling Nemotron project.
    sibling = Path(__file__).resolve().parent.parent / "Nemotron_Generator_Integration" / "outputs" / "sp_tasks.json"
    if sibling.exists():
        real_tasks = json.loads(sibling.read_text(encoding="utf-8"))
        assert len(real_tasks) == 54
        p = ParticlePosterior.from_gaussian(np.zeros(2), np.diag([1.5, .7]), 1024, seed=2026)
        random_names = ("NONE_ASC", "WIFI_H")
        asked = set()
        holdout = {"B1_Q8", "B1_Q9"}  # TEST ONLY, not a proposed evaluation holdout.
        for response in ("A", "B", "NONE"):
            tid, score = select_next_task(p, real_tasks, person, beta, random_names, asked_task_ids=asked, heldout_task_ids=holdout, context="transfer")
            assert tid not in asked | holdout and tid.startswith(("B1_", "B2_"))
            assert np.isfinite(score) and score >= 0
            asked.add(tid)
            q = next(t for t in real_tasks if t["task_id"] == tid)
            p.observe(q, person, beta, random_names, response)
        assert p.n_observed == 3 and len(asked) == 3
        assert 0 < p.effective_sample_size <= 1024
        print("PASS: 54 real tasks, transfer-only selection, three unique sequential questions")
    else:
        print("SKIP: real tasks (sibling Nemotron_Generator_Integration/outputs/sp_tasks.json missing)")
    print("NOTE: toy prior/fixed beta only; no human fitting or predictive performance claim")


if __name__ == "__main__":
    run()
