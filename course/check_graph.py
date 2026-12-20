"""Regression check for focal-label masking in both graph inference paths."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gnn/code"))
import experiment as ex


def main():
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    task_data = ex._load_tasks(ROOT / "bayesian/sp_tasks.json")
    tasks, _ = ex._task_objects(*task_data)
    group = ex.SplitData(("peer", "target"), np.zeros((2, 9), dtype=np.float32),
                         np.tile(np.arange(54) % 4, (2, 1)))
    held_out = ex.SplitData(("held-out",), group.profile_features[:1], group.choices[:1])
    data = ex.SurveyData("mnl", group, ex._empty_split(), held_out, *task_data, 3, 162, 2026, {})
    history = ex.SurveyState(ex.Profile("target", (0.,) * 9), "transfer").append(tasks["B1_Q2"], 1)
    graph, target, lookup = ex._focal_graph(data, [0, 1, 1], history)
    assert graph.user_uuids == ("peer", "target")
    assert (graph.observed_choices[target] >= 0).sum() == 1
    assert graph.observed_choices[target, lookup["B1_Q2"]] == 1
    assert not graph.reference_users[target]
    # Perturb every hidden answer, including the label being predicted.
    altered = group.choices.copy()
    altered[1] = (altered[1] + 1) % 4
    changed = replace(data, train=replace(group, choices=altered),
                      test=replace(held_out, choices=(held_out.choices + 1) % 4))
    other, _, _ = ex._focal_graph(changed, [0, 1, 1], history)
    assert torch.equal(graph.observed_choices, other.observed_choices)
    model = ex.UserItemGNN(hidden_dim=8, num_hops=2).eval()
    query = [tasks["B1_Q3"]]
    # Cache only the peer as a reference, just as the evaluation split does.
    before = ex.GraphPredictor([model], data, [[0]]).predict(history, query)
    after = ex.GraphPredictor([model], changed, [[0]]).predict(history, query)
    with torch.no_grad():
        direct = model.choice_logits(graph, [target], [lookup["B1_Q3"]]).softmax(-1).numpy()
    np.testing.assert_allclose(before, after, atol=0, rtol=0)
    np.testing.assert_allclose(before, direct, atol=1e-6)
    print("PASS: focal edges, duplicate masking, hidden-label perturbation and cached predictions")


if __name__ == "__main__":
    main()
