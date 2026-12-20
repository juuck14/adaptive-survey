"""Collect four policies against one frozen bank; keep pilots separate."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BAYES = ROOT / "bayesian/code"


def run(script, *args, python=sys.executable):
    subprocess.run([str(python), str(script), *map(str, args)], check=True, cwd=ROOT)


def collect(work, method, generator, pilot=False, prior_python=sys.executable):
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
            "--batch-size", 64, "--maxiter", 400, "--output", prior, python=prior_python)
        fit = json.loads(prior.read_text())
        if not fit["optimizer_converged"] or fit["n_train_people"] != 1200:
            raise ValueError("Invalid prior fit")
        seeds = work / "particle_seeds.json"
        if seeds.is_file():
            common += ["--particle-seeds", seeds]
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
        stream_path = work / f"policy_streams_{rep:02}.json"
        tie_seeds = None
        if method == "non_graph" and stream_path.is_file():
            tie_seeds = {uid: v[0] for uid, v in json.loads(stream_path.read_text()).items()}
        run_team(prepared, generator, method, rep, output, checkpoint=checkpoint, tie_seeds=tie_seeds,
                 limit_per_context=2 if pilot else None, accelerated=method == "non_graph")
        print(f"{generator} {method} rep {rep} complete", flush=True)


def collect_unit(args):
    """Mark a unit complete only after its entire collection succeeds."""
    from course.simulation import digest
    from uuid import uuid4

    work, method, generator, pilot, resume, prior_python = args
    prior_env = str(prior_python) if method == "bayesian" and str(prior_python) != sys.executable else None
    out = work / ("pilot" if pilot else "study") / method / generator
    marker = out / "complete.json"
    prefix = "PILOT_ONLY_" if pilot and method == "bayesian" else ""
    names = [f"{prefix}responses_rep{i:02}_{generator}_{method}.csv"
             for i in range(1, 2 if pilot else 11)]
    prepared = digest(work / "prepared/prepared.json")
    if resume and marker.exists():
        saved = json.loads(marker.read_text())
        if (saved.get("prior_python") != prior_env or saved["prepared"] != prepared or
                set(saved["files"]) != set(names) or
                any(digest(out / f) != saved["files"][f] for f in names)):
            raise ValueError(f"Changed collection or preparation in {out}. Use a fresh --work path.")
        return f"Reusing {method} {generator}"
    if resume and out.exists():
        backup = out.with_name(f"{generator}.interrupted-{uuid4().hex[:8]}")
        out.rename(backup)
        print(f"Preserved incomplete collection in {backup}", flush=True)
    collect(work, method, generator, pilot=pilot, prior_python=prior_python)
    saved = dict(prepared=prepared, prior_python=prior_env, files={f: digest(out / f) for f in names})
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps(saved, indent=2))
    temp.replace(marker)
    return f"Completed {method} {generator}"
