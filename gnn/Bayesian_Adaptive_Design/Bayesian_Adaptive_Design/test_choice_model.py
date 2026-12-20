"""Run with `python test_choice_model.py`; requires only numpy."""
import json
from pathlib import Path
import numpy as np
from choice_model import (
    ALTERNATIVES, ATTRIBUTES, FEATURE_INDEX, FEATURE_NAMES,
    build_fixed_matrix, build_random_matrix, choice_probabilities,
    log_choice_probability, task_context,
)


def example_task():
    a = {name: 0 for name in ATTRIBUTES}
    b = {name: 0 for name in ATTRIBUTES}
    c = {name: 0 for name in ATTRIBUTES}
    a["WIFI_H"] = 1
    a["ENV_2"] = 1
    a["MSA_F"] = 1
    b["WIFI_B"] = 1
    c["MSA_P"] = 1
    return {"task_id": "B1_Q1", "block": 1, "time_code": "2H", "alternatives": [a, b, c, {}]}


def example_person():
    return dict(GEN_Z=1, GEND_F=1, GEND_O=0, GEND_PNO=0,
                EDU_1=0, EDU_2=0, EDU_3=0, EDU_5=1, EDU_6=0)


def run():
    task, person = example_task(), example_person()
    beta = np.zeros(len(FEATURE_NAMES))  # Deliberately invented test values, NOT RG coefficients.
    p = choice_probabilities(task, person, beta)
    assert np.allclose(p, [0.25] * 4)
    x = build_fixed_matrix(task, person)
    assert x.shape == (4, 34)
    assert x[0, FEATURE_INDEX["MSA_FxGENZ"]] == 1
    assert x[0, FEATURE_INDEX["MSA_FxGENDf"]] == 1
    assert x[0, FEATURE_INDEX["ENV_2xEDU_5"]] == 1
    assert x[3, FEATURE_INDEX["NONE_LAYOVER"]] == 0
    assert task_context(task) == "transfer"

    beta[FEATURE_INDEX["WIFI_H"]] = 1.5
    p = choice_probabilities(task, person, beta)
    assert p[0] > p[1] and p[0] > p[2]
    # A positive NONE-specific random preference increases NONE probability.
    p_none = choice_probabilities(task, person, beta, ["NONE_ASC"], [3.0])
    assert p_none[3] > p[3]
    z = build_random_matrix(task, person, ["NONE_ASC", "WIFI_H"])
    assert z.shape == (4, 2) and z[3, 0] == 1 and z[0, 1] == 1
    assert np.isclose(np.exp(log_choice_probability(task, person, beta, "A")), p[0])

    # Stable with extreme utility values.
    beta[FEATURE_INDEX["WIFI_H"]] = 1000.0
    p = choice_probabilities(task, person, beta)
    assert np.isfinite(p).all() and np.isclose(p.sum(), 1)

    # If the matching Nemotron project exists, validate the real 54-task catalog.
    sibling = Path(__file__).resolve().parent.parent / "Nemotron_Generator_Integration" / "outputs" / "sp_tasks.json"
    if sibling.exists():
        tasks = json.loads(sibling.read_text(encoding="utf-8"))
        assert len(tasks) == 54
        contexts = {"transfer": 0, "layover": 0, "stopover": 0}
        beta = np.zeros(len(FEATURE_NAMES))
        for t in tasks:
            context = task_context(t)
            contexts[context] += 1
            p = choice_probabilities(t, person, beta)
            assert np.isclose(p.sum(), 1) and np.isfinite(p).all()
            assert set(ALTERNATIVES) == {"A", "B", "C", "NONE"}
        assert contexts == {"transfer": 18, "layover": 18, "stopover": 18}
        print("PASS: all 54 real tasks, 18 per context")
    else:
        print("NOTE: real 54-task catalog not found in sibling folder; toy task tests only")

    print("PASS: independent survey features, stable choice probabilities, random-effect interface")
    print("NOTE: no fitting, posterior inference, or EIG is implemented in this stage")


if __name__ == "__main__":
    run()
