"""Verify the public study design and the collection restart boundary."""
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_regenerate_both_environments(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from course import simulation as sim

    profiles, streams = sim.read_design()
    assert len(profiles) == 20
    assert set(streams[0]) == {"index", "stratum", "mnl_choice_seed", "panel_choice_seed",
                              "taste_seed", "particle_seed"}
    tasks = sim.task_list()
    assert Counter(t["context"] for t in tasks) == dict.fromkeys(sim.CONTEXT.values(), 18)
    bank = np.asarray(list(sim.simulate(profiles, streams, sim.calibrations(), tasks)), dtype=np.int8)
    assert bank.shape == (15907, 2, 54)
    assert hashlib.sha256(bank.tobytes()).hexdigest() == sim.BANK_DIGEST


def test_paired_design(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from course import simulation as sim

    learners = list(sim.rows(sim.DESIGN / "learners.csv"))
    assert Counter(r["split"] for r in learners) == {"train": 1200, "validation": 300}
    train_val = {int(r["index"]) for r in learners}
    assert len(train_val) == 1500
    reserved = set()
    for rep in range(1, 11):
        sample = list(sim.rows(sim.DESIGN / f"assignments_{rep:02}.csv"))
        assert set(sample[0]) == {"round", "index", "sample_id", "tie_seed", "graph_sort_key"}
        assert {int(r["round"]) for r in sample} == {rep}
        assert Counter(r["sample_id"][:3] for r in sample) == dict.fromkeys(sim.CONTEXT, 500)
        assert len({int(r["index"]) for r in sample}) == 1500
        assert len({r["sample_id"] for r in sample}) == 1500
        assert all(0 <= int(r[k]) < 2**64 for k in ["tie_seed", "graph_sort_key"] for r in sample)
        reserved.update(int(r["index"]) for r in sample)
    assert len(reserved) == 14407 and reserved.isdisjoint(train_val)
    assert train_val | reserved == set(range(1, 15908))


@pytest.mark.parametrize("method,pilot", [("fixed", False), ("bayesian", True)])
def test_resume_verifies_all_files(tmp_path, monkeypatch, method, pilot):
    monkeypatch.syspath_prepend(str(ROOT))
    from course import survey

    (tmp_path / "prepared").mkdir()
    (tmp_path / "prepared/prepared.json").write_text("{}")
    output = tmp_path / ("pilot" if pilot else "study") / method / "mnl"
    output.mkdir(parents=True)
    (output / "partial").write_text("interrupted")
    calls = []

    def collect(work, method, generator, pilot, prior_python):
        calls.append(method)
        output.mkdir()
        prefix = "PILOT_ONLY_" if pilot else ""
        for n in range(1, 2 if pilot else 11):
            (output / f"{prefix}responses_rep{n:02}_mnl_{method}.csv").write_text(str(n))

    monkeypatch.setattr(survey, "collect", collect)
    unit = (tmp_path, method, "mnl", pilot, True, "python")
    assert survey.collect_unit(unit).startswith("Completed")
    assert next(output.parent.glob("mnl.interrupted-*/partial")).read_text() == "interrupted"
    assert survey.collect_unit(unit).startswith("Reusing")
    assert calls == [method]
    if method == "bayesian":
        with pytest.raises(ValueError, match="Changed collection"):
            survey.collect_unit((*unit[:-1], "another-python"))
    next(output.glob("*.csv")).write_text("changed")
    with pytest.raises(ValueError, match="Changed collection"):
        survey.collect_unit(unit)


def test_full_grid_outputs(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from course.recovery import summarize, metrics

    cases = [{**r, "reference": 0., "estimate": r["error"],
              "at_sd_bound": r["family"] == "random_sd" and r["coefficient"] == "term0"}
             for r in metrics.fixture()]
    curves, tables = summarize(cases)
    metrics.check_fixture(tables)
    assert len(curves) == 84
    assert len(tables["comparison_9_questions"]) == 12
    assert len(tables["coefficient_estimates"]) == len(tables["coefficient_errors"]) == 18200
    assert all(r["total_sd_bounds"] == (10 if r["family"] == "random_sd" else 0)
               for r in tables["comparison_9_questions"])
    assert "estimate" not in tables["coefficient_errors"][0]
    assert "error" not in tables["coefficient_estimates"][0]


def test_separate_interpreter_only_fits_prior(tmp_path, monkeypatch):
    import json
    import sys

    monkeypatch.syspath_prepend(str(ROOT))
    from course import survey

    commands = []

    def record(cmd, *, check, cwd):
        commands.append(cmd)
        if cmd[1].endswith("fit_synthetic_prior_full.py"):
            prior = Path(cmd[cmd.index("--output") + 1])
            prior.write_text(json.dumps({"optimizer_converged": True, "n_train_people": 1200}))

    monkeypatch.setattr(survey.subprocess, "run", record)
    alternate = tmp_path / "prior/bin/python"
    survey.collect(tmp_path, "bayesian", "panel_mmnl", pilot=True, prior_python=alternate)
    assert len(commands) == 2
    assert commands[0][0] == str(alternate)
    assert commands[1][0] == sys.executable
    assert commands[1][1].endswith("run_synthetic_bayesian.py")
