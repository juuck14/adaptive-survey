"""Run the paired SP experiment. Start with --help or a small pilot.

    python code/main.py --per-context 30 --repeats 2 --output code/outputs/pilot01
    python code/main.py --study --output code/outputs/study01
    python code/main.py --blocks even --output code/outputs/pilot-even
    python code/main.py --prediction-holdout 2 --output code/outputs/prediction-pilot
"""
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import argparse

from experiment import ExperimentConfig, run_experiment


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, help="A NEW output directory")
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--study", action="store_true", help="500/context x 10 repeats; 5-member ensembles, full training, 256 integration draws")
    preset.add_argument("--slide-study", action="store_true", help="Graph only: train 1200/validation 300, human-607 joint support, 500/context x 10, one 2-hop model without bootstrap")
    parser.add_argument("--per-context", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--scenarios", nargs="+", choices=("mnl", "mmnl"))
    parser.add_argument("--methods", nargs="+", choices=("fixed", "bayesian", "non_graph", "graph"))
    parser.add_argument("--blocks", choices=("odd", "even"), default="odd")
    parser.add_argument("--prediction-holdout", type=int, choices=(0, 2), default=0)
    parser.add_argument("--response-mode", choices=("bank", "fresh"), default="bank")
    parser.add_argument("--train-size", type=int)
    parser.add_argument("--val-size", type=int)
    parser.add_argument("--learner-split", type=Path, help="Reuse exact train/validation UUID lists from a split JSON")
    parser.add_argument("--profile-support", choices=("all", "human607"))
    parser.add_argument("--bootstrap-training", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--ensemble", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--validation-episodes", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--gnn-hops", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--draws", type=int)
    parser.add_argument("--fit-max-iter", type=int)
    parser.add_argument("--prior-max-iter", type=int)
    parser.add_argument("--particles", type=int)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=2)
    return parser.parse_args(argv)


def build_config(args):
    config = ExperimentConfig()
    if args.study or args.slide_study:
        config = replace(config, per_context=500, repeats=10, ensemble_size=5,
                         epochs=120, episodes_per_epoch=1024, validation_episodes=720,
                         patience=30, batch_size=32, integration_draws=256,
                         fit_max_iter=1000, prior_max_iter=1000, particles=512)
    if args.slide_study:
        config = replace(config, train_size=1200, val_size=300, methods=("graph",),
                         ensemble_size=1, bootstrap_training=False, training_profile_support="human607")
    names = {"per_context": "per_context", "repeats": "repeats", "train_size": "train_size",
             "val_size": "val_size", "ensemble": "ensemble_size", "epochs": "epochs",
             "episodes": "episodes_per_epoch", "batch_size": "batch_size",
             "validation_episodes": "validation_episodes", "patience": "patience",
             "draws": "integration_draws", "fit_max_iter": "fit_max_iter",
             "prior_max_iter": "prior_max_iter", "particles": "particles",
             "learner_split": "learner_split_path", "profile_support": "training_profile_support",
             "bootstrap_training": "bootstrap_training"}
    overrides = {target: getattr(args, name) for name, target in names.items() if getattr(args, name) is not None}
    overrides.update(base_blocks=args.blocks, prediction_holdout=args.prediction_holdout,
                     response_mode=args.response_mode, seed=args.seed, gnn_hops=args.gnn_hops,
                     hidden_dim=args.hidden_dim, num_threads=args.threads)
    if args.scenarios:
        overrides["scenarios"] = tuple(args.scenarios)
    if args.methods:
        overrides["methods"] = tuple(args.methods)
    overrides["output_dir"] = args.output or config.output_dir.with_name(
        ("slide-study-" if args.slide_study else "study-" if args.study else "pilot-")
        + datetime.now().strftime("%Y%m%d-%H%M%S"))
    return replace(config, **overrides)


def main(argv=None):
    return run_experiment(build_config(parse_args(argv)))


if __name__ == "__main__":
    main()
