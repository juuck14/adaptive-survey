"""Check the grouped replication path without saved estimates or scores."""
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "datasets" / "fixed_mnl"


def test_fixed_mnl_with_checkout_only(tmp_path):
    run = subprocess.run([sys.executable, "-I", str(ROOT / "reproduce.py"), "fixed-mnl"],
                         cwd=tmp_path, capture_output=True, text=True, check=True)
    table = [line.split() for line in run.stdout.splitlines()[2:]]
    assert [int(row[0]) for row in table] == list(range(3, 10))
    for _, bias, rmse in table:
        assert 0 < float(bias) <= float(rmse) < float("inf")
    assert not list(tmp_path.iterdir())


def test_grouped_inputs_only():
    for context in ("transfer", "layover", "stopover"):
        with (BANK / f"{context}.csv").open() as f:
            records = csv.DictReader(f)
            assert records.fieldnames == ["round", "task", "stratum", "A", "B", "C", "NONE"]
            data = list(records)
        assert len(data) == 10 * 18 * 20
        assert sum(int(r[a]) for r in data for a in ("A", "B", "C", "NONE")) == 90000


def test_fit_without_scoring_targets(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from course import fixed_mnl as m
    for name in ("transfer", "layover", "stopover", "strata"):
        filename = f"{name}.csv"
        (tmp_path / filename).write_bytes((BANK / filename).read_bytes())
    estimates = m.fit([9], tmp_path)
    assert len(estimates) == 10
    assert all(len(beta) == 30 and np.isfinite(beta).all() for beta in estimates.values())
    with pytest.raises(FileNotFoundError):
        m.score(estimates, tmp_path)
    targets = tmp_path / "mnl_truth.csv"
    targets.write_bytes((BANK / targets.name).read_bytes())
    stats = m.score(estimates, tmp_path)["mnl_mean", "fixed", 9]
    with targets.open() as f:
        truth = np.array([float(r["generating_value"]) for r in csv.DictReader(f)])
    errors = np.stack(list(estimates.values())) - truth
    assert np.isclose(stats["pooled_rmse"], np.sqrt(np.mean(errors**2)))
    assert np.isclose(stats["mean_abs_coefficient_bias"], np.abs(errors.mean(axis=0)).mean())
