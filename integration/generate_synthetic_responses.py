
from pathlib import Path
import os
import sys
import json

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
GENERATOR_DIR = Path(os.environ.get("SURVEY_WORK", PROJECT_DIR.parent / "outputs/course")) / "Response_Generator_Handoff"

sys.path.insert(0, str(GENERATOR_DIR))

from response_generator import ResponseGenerator, PERSON_FIELDS


# Simulation settings
N_PER_CONTEXT = 10
SEED = 2026

CONTEXT_BY_BLOCK = {
    1: "transfer",
    2: "transfer",
    3: "layover",
    4: "layover",
    5: "stopover",
    6: "stopover"
}

TIME_BY_CONTEXT = {
    "transfer": "2H",
    "layover": "12H",
    "stopover": "24H"
}


def main():
    # 1. Load Nemotron profiles
    profiles = pd.read_csv(
        GENERATOR_DIR.parent / "nemotron_mapped.csv"
    )

    # Select 30 distinct respondents for testing
    n_total = N_PER_CONTEXT * 3

    profiles = profiles.sample(
        n=n_total,
        random_state=SEED,
        replace=False
    ).reset_index(drop=True)

    # 2. Load actual SP tasks
    with open(
        GENERATOR_DIR.parent / "sp_tasks.json",
        encoding="utf-8"
    ) as f:
        tasks = json.load(f)

    assert len(tasks) == 54

    # 3. Set up response generators and RNGs
    mnl = ResponseGenerator("mnl")
    mmnl = ResponseGenerator("mmnl")

    mnl_rng = np.random.default_rng(SEED + 1)
    mmnl_rng = np.random.default_rng(SEED + 2)
    taste_rng = np.random.default_rng(SEED + 3)

    results = []

    # 4. Generate responses by context
    contexts = ["transfer", "layover", "stopover"]

    for context_idx, context in enumerate(contexts):

        start = context_idx * N_PER_CONTEXT
        end = start + N_PER_CONTEXT

        respondents = profiles.iloc[start:end]

        context_tasks = sorted(
            [
                task for task in tasks
                if CONTEXT_BY_BLOCK[task["block"]] == context
            ],
            key=lambda task: (task["block"], task["cset"])
        )

        assert len(context_tasks) == 18

        for task in context_tasks:
            assert task["time_code"] == TIME_BY_CONTEXT[context]

        for _, row in respondents.iterrows():

            person = {
                field: int(row[field])
                for field in PERSON_FIELDS
            }

            # Draw MMNL taste once per respondent
            taste = mmnl.draw_person_taste(taste_rng)

            for task_info in context_tasks:

                alternatives = task_info["alternatives"]

                mnl_choice, _ = mnl.sample_response(
                    alternatives,
                    context,
                    person,
                    mnl_rng
                )

                mmnl_choice, _ = mmnl.sample_response(
                    alternatives,
                    context,
                    person,
                    mmnl_rng,
                    taste=taste
                )

                results.append({
                    "uuid": row["uuid"],
                    "context": context,
                    "task_id": task_info["task_id"],
                    "block": task_info["block"],
                    "time_code": task_info["time_code"],
                    "mnl_choice": mnl_choice,
                    "mmnl_choice": mmnl_choice
                })

    # 5. Save fixed response realizations
    output = pd.DataFrame(results)

    assert len(output) == N_PER_CONTEXT * 3 * 18
    assert not output.duplicated(
        ["uuid", "task_id"]
    ).any()

    output_path = (
        OUTPUT_DIR / "synthetic_responses_smoke_test.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)

    print("Synthetic response generation completed!")
    print("\nResponses by context:")
    print(output.groupby("context").size())

    print("\nUnique respondents:", output["uuid"].nunique())
    print("Total response records:", len(output))
    print("\nMNL choice distribution:")
    print(output["mnl_choice"].value_counts())
    print("\nMMNL choice distribution:")
    print(output["mmnl_choice"].value_counts())
    print("\nSaved to:", output_path)


if __name__ == "__main__":
    main()
