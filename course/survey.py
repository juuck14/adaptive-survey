"""Collect four policies against one frozen bank; keep pilots separate."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BAYES = ROOT / "bayesian/code"


def run(script, *args):
    subprocess.run([sys.executable, str(script), *map(str, args)], check=True, cwd=ROOT)


def collect(work, method, generator, pilot=False):
    root = work / ("pilot" if pilot else "study")
    output = root / method / generator
    if output.exists():
        raise FileExistsError(f"Choose a fresh destination or move the previous run: {output}")
    output.mkdir(parents=True)
    if method == "graph":
        run(ROOT / "course/graph_survey.py", work, output,
            "mmnl" if generator == "panel_mmnl" else "mnl", *(["--pilot"] if pilot else []))
        return

    if method == "bayesian":
        prior = output / "prior.json"
        random = "NONE_ASC" if generator == "mnl" else "NONE_ASC,DNS_B,ENG_B,ENV_2"
        common = ["--generator", generator, "--split-manifest", work / "split.csv", "--seed", 2026]
        run(BAYES / "fit_synthetic_prior_full.py", *common, "--train-responses", work / "train.csv",
            "--profiles", work / "nemotron_mapped.csv", "--train-uuid-file", work / "train_uuids.csv",
            "--random-features", random, "--question-mode", "all54", "--draws", 64,
            "--batch-size", 64, "--maxiter", 400, "--output", prior)
        fit = json.loads(prior.read_text())
        if not fit["optimizer_converged"] or fit["n_train_people"] != 1200:
            raise ValueError("Invalid prior fit")
        for rep in range(1, 2 if pilot else 11):
            run(BAYES / "run_synthetic_bayesian.py", *common, "--prior", prior,
                "--sample", work / f"sampled_respondents_rep{rep:02}.csv",
                "--test-responses", work / "test.csv", "--particles", 512,
                "--output-dir", output, *(["--limit", 6] if pilot else []))
        return

    from adaptive_survey.team_handoff import run_team, train_team
    prepared = work / "prepared"
    checkpoint = None
    if method == "non_graph":
        from adaptive_survey.training import TrainingConfig
        checkpoint = output / "deep_sets.pt"
        settings = TrainingConfig(ensemble_size=1, bootstrap_respondents=False, seed=2026,
                                  max_history=9, validation_episodes=4 if pilot else 720,
                                  epochs=1 if pilot else 120, episodes_per_epoch=16 if pilot else 1024)
        train_team(prepared, generator, checkpoint, config=settings)
    for rep in range(1, 2 if pilot else 11):
        run_team(prepared, generator, method, rep, output, checkpoint=checkpoint,
                 limit_per_context=2 if pilot else None, accelerated=method == "non_graph")
        print(f"{generator} {method} rep {rep} complete", flush=True)
