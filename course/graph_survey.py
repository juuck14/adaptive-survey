"""Use the archived GNN's training and collection routines in their own process."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1] / "gnn"
sys.path.insert(0, str(ROOT / "code"))
import experiment as ex
from main import parse_args, build_config
import torch


def collect(work, output, scenario, pilot=False):
    hashes = json.loads((ROOT / "source_snapshot_sha256.json").read_text())
    for name, expected in hashes.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"GNN source differs from the experiment: {name}")
    cfg = build_config(parse_args(["--slide-study"]))
    settings = json.loads((ROOT / "run_settings.json").read_text())
    for key, value in settings.items():
        if json.loads(json.dumps(getattr(cfg, key))) != value:
            raise ValueError(f"GNN preset mismatch: {key}")
    cfg = replace(cfg, data_dir=work, samples_dir=work, scenarios=(scenario,),
                  learner_split_path=work / "pretraining_split.json", output_dir=output)
    if pilot:
        cfg = replace(cfg, epochs=1, episodes_per_epoch=4, batch_size=2,
                      validation_episodes=4, per_context=2, repeats=1)
    torch.set_num_threads(cfg.num_threads)
    prepared = ex.prepare_experiment(cfg)
    data = prepared["datasets"][scenario]
    predictor = ex.train_learner("graph", data, prepared["protocol"], prepared["tasks"],
                                 cfg, output / "models" / scenario)
    generator = "mnl" if scenario == "mnl" else "panel_mmnl"
    for rep, sample in prepared["cohorts"].items():
        # Preserve the original within-stratum order even after replacing UUIDs.
        stream_path = work / f"policy_streams_{rep:02}.json"
        if stream_path.is_file() and not pilot:
            streams = json.loads(stream_path.read_text())
            sample.sort(key=lambda r: (ex.CONTEXTS.index(r["context"]), r["stratum_id"], streams[r["uuid"]][1]))
        bank = ex._bank_for_repeat(data, sample, cfg, prepared["task_records"], rep)
        path = output / f"responses_rep{rep:02}_{generator}_graph.csv"
        ex.run_survey(sample, scenario, "graph", bank, prepared["protocol"], prepared["tasks"],
                      prepared["task_records"], predictor, cfg, path)
        subprocess.run([sys.executable, str(cfg.handoff_dir / "validate_and_convert.py"),
                        str(path), "--expect-respondents", str(len(sample)),
                        "--expect-per-context", str(cfg.per_context)], check=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], "--pilot" in sys.argv)
