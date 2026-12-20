"""Estimate nine-question Bayesian responses with the shared MNL/MMNL estimators."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import importlib.util
import json
import sys

output_root = Path(__file__).resolve().parents[1]
shared_path = output_root / "parameter_recovery_20261121" / "fit_recovery.py"
module_spec = importlib.util.spec_from_file_location("shared_survey_recovery", shared_path)
recovery = importlib.util.module_from_spec(module_spec)
sys.modules[module_spec.name] = recovery
module_spec.loader.exec_module(recovery)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("response_directory", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    output = Path(__file__).resolve().parent
    (output / "fits").mkdir(exist_ok=True)
    specification = recovery.Specification(recovery.GENERATOR, recovery.HANDOFF)
    scenarios = ("mnl", "panel_mmnl")
    inputs = [args.response_directory / f"responses_rep{rep:02}_{scenario}_bayesian.csv"
              for scenario in scenarios for rep in range(1, 11)]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    def fit(path):
        return recovery.fit(path, recovery.RUN.fullmatch(path.name), specification,
                            11, output, "bayesian_shared_1200_20261202", None)

    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        fits = list(workers.map(fit, inputs))
    assert len(fits) == 20 and all(fit["respondents"] == 1500 and fit["tasks"] == 13500
                                    and fit["mean_rank"] == 30 for fit in fits)
    recovery.summarize(fits, output)

if __name__ == "__main__":
    main()
