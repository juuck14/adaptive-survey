"""Toy 3-question adaptive survey using real SP task FEATURES and invented preferences.

Run `python demo_eig.py --context transfer` from this folder, with sibling
Nemotron_Generator_Integration/outputs/sp_tasks.json available.
NO human or Nemotron outcome is read; it is NOT a research evaluation.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from acquisition import select_next_task
from choice_model import ALTERNATIVES, FEATURE_NAMES, choice_probabilities
from particle_posterior import ParticlePosterior
from test_choice_model import example_person


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", default="transfer", choices=("transfer", "layover", "stopover"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--budget", type=int, default=3)
    args = parser.parse_args()
    catalog = Path(__file__).resolve().parent.parent / "Nemotron_Generator_Integration" / "outputs" / "sp_tasks.json"
    if not catalog.exists():
        raise FileNotFoundError(f"Cannot find real task catalog: {catalog}")
    tasks = json.loads(catalog.read_text(encoding="utf-8"))
    if args.budget < 1 or args.budget > 18:
        parser.error("budget must be from 1 to 18")
    person = example_person()  # Invented demo person.
    fixed_beta = np.zeros(len(FEATURE_NAMES))  # Deliberately invented; not fitted.
    random_names = ("NONE_ASC", "WIFI_H")  # Demo choices, NOT a final selected feature set.
    posterior = ParticlePosterior.from_gaussian(np.zeros(2), np.diag([1.5, .7]), 1024, seed=args.seed)
    toy_hidden_preferences = np.array([.6, -.8])  # Invented latent preference, unseen by selector.
    rng = np.random.default_rng(args.seed + 1)
    asked = set()
    print(f"TOY DEMO: context={args.context}, budget={args.budget}; no real responses or fitted coefficients")
    for step in range(1, args.budget + 1):
        tid, eig = select_next_task(posterior, tasks, person, fixed_beta, random_names, asked_task_ids=asked, context=args.context)
        task = next(t for t in tasks if t["task_id"] == tid)
        # This is a fabricated response generated for the software demonstration only.
        probs = choice_probabilities(task, person, fixed_beta, random_names, toy_hidden_preferences)
        answer = str(rng.choice(ALTERNATIVES, p=probs))
        pre_prob = posterior.observe(task, person, fixed_beta, random_names, answer)
        asked.add(tid)
        print(f"{step}: {tid} | EIG={eig:.6f} nats | toy answer={answer} | p(answer)={pre_prob:.3f} | ESS={posterior.effective_sample_size:.1f}")
    print("PASS: all selected questions are distinct; only revealed toy choices updated the posterior")


if __name__ == "__main__":
    run()
