"""Small end-to-end verification of 54-task generation and RNG reproducibility.

Run from anywhere: python test_all_context_responses.py
Requires the sibling Response_Generator_Handoff and mapped profile/task inputs.
"""
from collections import Counter
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

PROJECT_DIR = Path(__file__).resolve().parent
SCRIPT = PROJECT_DIR / "generate_all_context_responses.py"


def execute(path: Path, *opts: str) -> list[dict]:
    subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(path), *opts],
        check=True,
        capture_output=True,
        text=True,
    )
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        first = execute(folder / "3.csv", "--limit", "3")
        larger = execute(folder / "5.csv", "--limit", "5")
        shifted = execute(folder / "shifted.csv", "--start", "1", "--limit", "2")
        assert len(first) == 3 * 54
        assert len(larger) == 5 * 54
        assert len(shifted) == 2 * 54
        assert first == larger[:len(first)]
        assert shifted == first[54:]
        assert len(set((x["uuid"], x["task_id"]) for x in larger)) == len(larger)
        contexts = Counter(x["context"] for x in first)
        assert contexts == {"transfer": 54, "layover": 54, "stopover": 54}
        per_person = Counter(x["uuid"] for x in larger)
        assert all(n == 54 for n in per_person.values())
        for row in larger:
            block = int(row["block"])
            expected_ctx = ["transfer", "transfer", "layover", "layover", "stopover", "stopover"][block-1]
            assert row["context"] == expected_ctx
            assert row["time_code"] == {"transfer": "2H", "layover": "12H", "stopover": "24H"}[expected_ctx]
            assert row["mnl_choice"] in {"A", "B", "C", "NONE"}
            assert row["mmnl_choice"] in {"A", "B", "C", "NONE"}
    print("PASS: 54 tasks/person, 18/context, MNL/MMNL choices, unique UUID-task, stable seed/ranges")


if __name__ == "__main__":
    main()
