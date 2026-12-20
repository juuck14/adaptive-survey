"""Generate fixed MNL/MMNL answers to all 54 SP tasks for Nemotron personas.

One persona answers all 18 tasks in each of the three *hypothetical* travel
contexts. The context comes from the task's original survey block, not from
any inferred travel history of the Nemotron persona.

Read profiles and write answers as streams so the full 400,832-person input
can be processed without loading all 21.6 million response rows into RAM.

Examples:
    python generate_all_context_responses.py --limit 3
    python generate_all_context_responses.py --limit 300 --output outputs/responses_300.csv
    python generate_all_context_responses.py

To make disjoint pieces, use --start and --limit with different --output files.
Sampling uses UUID-specific deterministic RNGs, so the same persona gets the
same answers regardless of the position/range of the run. Do not interpret
these offline responses as questions *already revealed* to an adaptive model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
import os

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
GENERATOR_DIR = Path(os.environ.get("SURVEY_WORK", PROJECT_DIR.parent / "outputs/course")) / "Response_Generator_Handoff"

if not (GENERATOR_DIR / "response_generator.py").is_file():
    raise SystemExit(
        "Response Generator not found. Run reproduce.py prepare and set "
        "SURVEY_WORK to the prepared work directory."
    )
sys.path.insert(0, str(GENERATOR_DIR))

from response_generator import (  # noqa: E402
    ALTERNATIVES,
    PERSON_FIELDS,
    ResponseGenerator,
)

DEFAULT_SEED = 2026
CONTEXT_BY_BLOCK = {
    1: "transfer", 2: "transfer",
    3: "layover", 4: "layover",
    5: "stopover", 6: "stopover",
}
TIME_BY_CONTEXT = {"transfer": "2H", "layover": "12H", "stopover": "24H"}
FIELDS = (
    "uuid", "context", "task_id", "block", "time_code",
    "mnl_choice", "mmnl_choice",
)


def load_tasks(path: Path) -> list[dict]:
    """Check the fixed survey task inventory before generating any responses."""
    with path.open(encoding="utf-8") as f:
        tasks = json.load(f)

    if not isinstance(tasks, list) or len(tasks) != 54:
        raise ValueError("Expected exactly 54 tasks in sp_tasks.json")

    seen = set()
    blocks = Counter()
    for task in tasks:
        block = int(task["block"])
        cset = int(task["cset"])
        task_id = task["task_id"]
        if block not in CONTEXT_BY_BLOCK or not 1 <= cset <= 9:
            raise ValueError(f"Invalid block/cset for task {task_id}")
        if task_id != f"B{block}_Q{cset}" or task_id in seen:
            raise ValueError(f"Duplicate or inconsistent task_id: {task_id}")
        if task["time_code"] != TIME_BY_CONTEXT[CONTEXT_BY_BLOCK[block]]:
            raise ValueError(f"Context/time mismatch for task: {task_id}")
        if len(task["alternatives"]) != 4:
            raise ValueError(f"Expected four alternatives in task {task_id}")
        seen.add(task_id)
        blocks[block] += 1

    if any(blocks[b] != 9 for b in range(1, 7)):
        raise ValueError("Expected nine tasks in every block")

    # Fixed order means the same UUID always visits the same 54 questions.
    return sorted(tasks, key=lambda t: (int(t["block"]), int(t["cset"])))


def person_rng(seed: int, uuid: str, stream: str) -> np.random.Generator:
    """Independent deterministic streams for each person, RNG purpose and seed."""
    key = f"{seed}\0{uuid}\0{stream}".encode("utf-8")
    seed_int = int.from_bytes(hashlib.blake2b(key, digest_size=16).digest(), "big")
    return np.random.default_rng(seed_int)


def checked_person(profile: dict[str, str]) -> tuple[str, dict[str, int]]:
    uuid = profile["uuid"].strip()
    if not uuid:
        raise ValueError("Blank UUID in mapped profiles")
    person = {field: int(profile[field]) for field in PERSON_FIELDS}
    if any(value not in (0, 1) for value in person.values()):
        raise ValueError(f"Non-binary person indicators for UUID {uuid}")
    if sum(person[k] for k in ("GEND_F", "GEND_O", "GEND_PNO")) > 1:
        raise ValueError(f"Conflicting gender indicators for UUID {uuid}")
    if sum(person[k] for k in ("EDU_1", "EDU_2", "EDU_3", "EDU_5", "EDU_6")) > 1:
        raise ValueError(f"Conflicting education indicators for UUID {uuid}")
    return uuid, person


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profiles", type=Path, default=GENERATOR_DIR.parent / "nemotron_mapped.csv",
                        help="Mapped Nemotron CSV input")
    parser.add_argument("--tasks", type=Path, default=GENERATOR_DIR.parent / "sp_tasks.json",
                        help="54-task JSON input")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "synthetic_responses_all_contexts.csv",
                        help="Output CSV; never overwrites without --overwrite")
    parser.add_argument("--limit", type=int, default=None,
                        help="Number of personas to process (default: all)")
    parser.add_argument("--start", type=int, default=0,
                        help="Zero-based starting profile row (default: 0)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Deterministic generation seed (default: 2026)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow overwriting an existing output CSV")
    parser.add_argument("--progress-every", type=int, default=1000,
                        help="Report progress after every N personas (default: 1000)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    if args.start < 0 or args.seed < 0 or args.progress_every < 1:
        parser.error("--start/--seed must be >= 0 and --progress-every >= 1")
    return args


def main() -> None:
    args = arguments()
    tasks = load_tasks(args.tasks)
    mnl = ResponseGenerator("mnl")
    mmnl = ResponseGenerator("mmnl")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary .partial file to avoid mistaking interrupted output
    # for a complete 400,832-person simulation. Final move is atomic locally.
    output = args.output.resolve()
    temporary = output.with_name(output.name + ".partial")
    if not args.overwrite and (output.exists() or temporary.exists()):
        raise SystemExit(
            f"Output already exists: {output if output.exists() else temporary}. "
            "Use a different --output path or --overwrite."
        )
    if output == args.profiles.resolve():
        raise SystemExit("Output path cannot be the mapped profile input")

    response_count = 0
    persona_count = 0
    by_context = Counter()
    mnl_choices = Counter()
    mmnl_choices = Counter()
    seen_uuids = set()

    # The input is 400k compact rows, but the output is 21.6m rows. Only one
    # person, its random streams, and one output record live in memory at once.
    with args.profiles.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"uuid", *PERSON_FIELDS}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Profile CSV missing columns: {sorted(required - set(reader.fieldnames or []))}")

        with temporary.open("w", encoding="utf-8", newline="", buffering=1024 * 1024) as target:
            writer = csv.writer(target)
            writer.writerow(FIELDS)

            for index, profile in enumerate(reader):
                if index < args.start:
                    continue
                if args.limit is not None and persona_count >= args.limit:
                    break

                uuid, person = checked_person(profile)
                if uuid in seen_uuids:
                    raise ValueError(f"Repeated UUID in chosen profile range: {uuid}")
                seen_uuids.add(uuid)

                # All 54 responses for the same individual share exactly one
                # 5-component MMNL taste draw. MNL/MMNL random streams do not
                # affect each other, or any other person's responses.
                mnl_rng = person_rng(args.seed, uuid, "mnl-choice")
                mmnl_rng = person_rng(args.seed, uuid, "mmnl-choice")
                taste_rng = person_rng(args.seed, uuid, "mmnl-taste")
                taste = mmnl.draw_person_taste(taste_rng)

                for task in tasks:
                    block = int(task["block"])
                    context = CONTEXT_BY_BLOCK[block]
                    alternatives = task["alternatives"]
                    mnl_choice, _ = mnl.sample_response(
                        alternatives, context, person, mnl_rng
                    )
                    mmnl_choice, _ = mmnl.sample_response(
                        alternatives, context, person, mmnl_rng, taste=taste
                    )
                    if mnl_choice not in ALTERNATIVES or mmnl_choice not in ALTERNATIVES:
                        raise ValueError("Generator produced an unknown choice")
                    writer.writerow((
                        uuid, context, task["task_id"], block,
                        task["time_code"], mnl_choice, mmnl_choice,
                    ))
                    response_count += 1
                    by_context[context] += 1
                    mnl_choices[mnl_choice] += 1
                    mmnl_choices[mmnl_choice] += 1

                persona_count += 1
                if persona_count % args.progress_every == 0:
                    print(f"Processed {persona_count:,} personas / {response_count:,} responses", flush=True)

    if persona_count == 0:
        temporary.unlink(missing_ok=True)
        raise SystemExit("No persona rows selected; check --start and --limit")
    if response_count != 54 * persona_count:
        raise ValueError("Unexpected response count: must be 54 per persona")
    if any(by_context[context] != 18 * persona_count for context in TIME_BY_CONTEXT):
        raise ValueError("Unexpected context count: must be 18 per context/persona")

    temporary.replace(output)
    print("\nAll-context synthetic response generation completed.")
    print(f"Personas: {persona_count:,}")
    print(f"Response rows: {response_count:,} (54 per persona)")
    print("Responses by context:", dict(by_context))
    print("MNL choices:", dict(mnl_choices))
    print("MMNL choices:", dict(mmnl_choices))
    print(f"Output: {output}")
    print("Note: All 54 outcomes are fixed offline; an adaptive method may see only queried task outcomes.")


if __name__ == "__main__":
    main()
