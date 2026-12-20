"""Re-estimate the chronological prefixes of the 1,200-respondent Bayesian runs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "parameter_recovery_20261121"))
import fit_recovery as recovery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("response_directory", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--budgets", type=int, nargs="+", choices=range(3, 9), default=[8, 7, 6, 5, 4])
    args = parser.parse_args()
    specification = recovery.Specification(recovery.GENERATOR, recovery.HANDOFF)
    inputs = [args.response_directory / f"responses_rep{rep:02}_{gen}_bayesian.csv"
              for gen in recovery.GENERATORS for rep in range(1, 11)]
    if any(not path.is_file() for path in inputs):
        raise FileNotFoundError("The 20 MNL and Panel MMNL Bayesian response paths are required")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for budget in args.budgets:
            output = HERE / f"budget_{budget:02}"
            (output / "fits").mkdir(parents=True, exist_ok=True)

            def fit(path):
                return recovery.fit(path, recovery.RUN.fullmatch(path.name), specification,
                                    11, output, "bayesian_shared_1200_20261202", None, budget)

            print(f"Estimating {budget} questions per respondent", flush=True)
            results = list(pool.map(fit, inputs))
            if not all(r["mean_rank"] == 30 and r["respondents"] == 1500 and r["tasks"] == 1500 * budget
                       for r in results):
                raise ValueError(f"Unexpected panel size or design rank at budget {budget}")
            recovery.summarize(results, output, print_overview=False)
            print(f"Budget {budget} finished", flush=True)


if __name__ == "__main__":
    main()
