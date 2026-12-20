"""Estimate budgets 4 through 8 from the seed-2026 Non-graph responses."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "parameter_recovery_20261121"))
import fit_recovery as recovery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    metadata = json.loads((args.submission / "verification/delivery_audit.json").read_text(encoding="utf-8"))
    audit = {r["run_id"]: r["sha256"] for r in metadata["run_summaries"]}
    spec = recovery.Specification(recovery.GENERATOR, recovery.HANDOFF)
    inputs = [args.submission / "responses" / f"responses_rep{rep:02}_{scenario}_non_graph.csv"
              for scenario in recovery.GENERATORS for rep in range(1, 11)]

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for budget in range(8, 3, -1):
            output = HERE / f"budget_{budget:02}"
            (output / "fits").mkdir(parents=True, exist_ok=True)

            def fit(path):
                return recovery.fit(path, recovery.RUN.fullmatch(path.name), spec, 11, output,
                                    "original", audit, budget)

            fits = list(pool.map(fit, inputs))
            assert all((r["respondents"], r["tasks"], r["mean_rank"]) == (1500, 1500 * budget, 30)
                       for r in fits)
            recovery.summarize(fits, output, print_overview=False)
            print(f"Budget {budget} finished", flush=True)


if __name__ == "__main__":
    main()
