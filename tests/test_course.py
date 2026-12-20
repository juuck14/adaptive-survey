"""Tests that do not require any original respondent files."""
import csv
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def test_sampling_coverage():
    run("-I", "verify_sampling.py")


def test_aggregation():
    run("-I", "verify_metrics.py", "--demo")


def test_verify_metrics(tmp_path):
    # Use the analytic fixture when the study inputs are unavailable.
    import importlib.util

    spec = importlib.util.spec_from_file_location("verify_metrics", ROOT / "verify_metrics.py")
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    folder = tmp_path / "tables"
    archive = ROOT / "data/DS50035_Project_Code.zip"
    if archive.exists() or (ROOT / "reference/mnl_errors.csv").exists():
        args = ["--handoff", str(archive)] if archive.exists() else []
        run("-I", "verify_metrics.py", *args, "--output", str(folder))
    else:
        tables = metrics.tables(*metrics.calculate(metrics.fixture()))
        metrics.write_tables(folder, tables)
        assert len(tables["per_run_rmse"]) == 840
        assert len(tables["budget_curves"]) == 84
    with (folder / "minimum_pooled.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    assert {r["method"] for r in rows} == {"bayesian", "graph", "non_graph"}


def test_graph_masking():
    pytest.importorskip("torch")
    run("course/check_graph.py")


@pytest.mark.parametrize("name", ["choice_model", "particle_posterior", "acquisition",
                                  "full_train_batch_equivalence", "stage7_integration",
                                  "validate_acquisition_policies"])
def test_bayesian(name):
    run(f"bayesian/code/test_{name}.py")
