#!/usr/bin/env python3
"""Rerun one full-pool model using an original team-results bundle."""
import argparse
from dataclasses import fields
import json
import logging
from pathlib import Path

import torch

from adaptive_survey.team_handoff import (train_team, read_prepared,
                                         TEAM_VALIDATION_EPISODES, TEAM_MAX_HISTORY)
from adaptive_survey.training import TrainingConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--prepared", type=Path,
                        help="Use newly prepared shared cohorts with the original hyperparameters")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generator", choices=("mnl", "panel_mmnl"), required=True)
    parser.add_argument("--validation-episodes", type=int, default=TEAM_VALIDATION_EPISODES)
    parser.add_argument("--max-history", type=int, default=TEAM_MAX_HISTORY)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    prepared = args.prepared or args.original / "reproducibility/prepared"
    old_path = args.original / "reproducibility/checkpoints" / f"{args.generator}.pt"
    old = torch.load(old_path, map_location="cpu", weights_only=True)
    previous = old["metadata"]
    kwargs = {key: value for key, value in previous["training_config"].items()
              if key in {field.name for field in fields(TrainingConfig)}}
    kwargs.update(ensemble_size=1, bootstrap_respondents=False,
                  validation_episodes=args.validation_episodes, max_history=args.max_history)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / f"{args.generator}.pt"
    result = train_team(prepared, args.generator, checkpoint, config=TrainingConfig(**kwargs))
    new = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metadata, *_ = read_prepared(prepared)
    current = new["metadata"]
    if args.prepared is None:
        for key in ("train_uuid_hash", "validation_uuid_hash"):
            if current[key] != previous[key]:
                raise ValueError(f"Original training/validation input changed: {key}")
        same_bank_settings = all(kwargs[key] == previous["training_config"][key]
                                 for key in ("validation_episodes", "max_history", "seed"))
        if same_bank_settings and current["validation_bank_hash"] != previous["validation_bank_hash"]:
            raise ValueError("Original validation bank changed with identical sampling settings")
    elif metadata.get("cohort_source") != "shared_uuid_csv":
        raise ValueError("New preparation must pin the shared train/validation UUID CSVs")
    if len(new["state_dicts"]) != 1 or current["bootstrap_unit"] is not None:
        raise ValueError("Expected exactly one model without respondent bootstrap")
    expected = len(metadata["train"])
    coverage = current["training_coverage"][0]
    if (coverage["sampled_respondents"] != expected or
            coverage["sampled_respondent_context_pairs"] != expected * 3):
        raise ValueError("Training has not used every training respondent/context")
    history = json.loads(Path(str(checkpoint) + ".training.json").read_text())["history"]
    best_row = next(row for row in history if row["member"] == 0 and
                    row["epoch"] == current["best_epochs"][0])
    result.update(validation_nll=best_row["val_loss"], training_config=kwargs,
                  training_coverage=coverage, validation_bank_hash=current["validation_bank_hash"],
                  cohort_source=metadata.get("cohort_source", "historical_auto_sample"),
                  cohort_hashes=metadata.get("cohort_hashes", {}))
    (args.output / f"{args.generator}_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
