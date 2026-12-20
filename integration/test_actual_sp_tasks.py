
from pathlib import Path
import os
import sys
import json

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
GENERATOR_DIR = Path(os.environ.get("SURVEY_WORK", PROJECT_DIR.parent / "outputs/course")) / "Response_Generator_Handoff"

sys.path.insert(0, str(GENERATOR_DIR))

from response_generator import (
    ResponseGenerator,
    ALTERNATIVES,
    PERSON_FIELDS,
)

# 1. Load mapped Nemotron respondents
profiles = pd.read_csv(
    GENERATOR_DIR.parent / "nemotron_mapped.csv",
    nrows=10
)

# 2. Load real SP questions
with open(
    GENERATOR_DIR.parent / "sp_tasks.json",
    encoding="utf-8"
) as f:
    tasks = json.load(f)

# Select one actual SP question
task_info = tasks[0]
task = task_info["alternatives"]

print("Task ID:", task_info["task_id"])
print("Time condition:", task_info["time_code"])
print("Respondents:", len(profiles))

# Map each task to its original survey context.
CONTEXT_BY_BLOCK = {
    1: "transfer",
    2: "transfer",
    3: "layover",
    4: "layover",
    5: "stopover",
    6: "stopover"
}

context = CONTEXT_BY_BLOCK[task_info["block"]]

# 3. Initialize generators
mnl = ResponseGenerator("mnl")
mmnl = ResponseGenerator("mmnl")

mnl_rng = np.random.default_rng(2026)
mmnl_rng = np.random.default_rng(2027)
taste_rng = np.random.default_rng(2028)

results = []

# 4. Generate responses for each synthetic respondent
for _, row in profiles.iterrows():

    person = {
        key: int(row[key])
        for key in PERSON_FIELDS
    }

    # One individual-specific taste draw per respondent
    taste = mmnl.draw_person_taste(taste_rng)

    mnl_choice, mnl_probs = mnl.sample_response(
        task, context, person, mnl_rng
    )

    mmnl_choice, mmnl_probs = mmnl.sample_response(
        task, context, person, mmnl_rng,
        taste=taste
    )

    result = {
        "uuid": row["uuid"],
        "task_id": task_info["task_id"],
        "time_code": task_info["time_code"],
        "test_context": context,
        "mnl_choice": mnl_choice,
        "mmnl_choice": mmnl_choice
    }

    for i, alt in enumerate(ALTERNATIVES):
        result[f"mnl_prob_{alt}"] = float(mnl_probs[i])
        result[f"mmnl_prob_{alt}"] = float(mmnl_probs[i])

    results.append(result)

# 5. Save results
output = pd.DataFrame(results)

output_path = (
    PROJECT_DIR / "outputs" / "test_actual_responses.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)
output.to_csv(output_path, index=False)

print("\nGenerated responses:")
print(output[
    ["uuid", "task_id", "mnl_choice", "mmnl_choice"]
].to_string(index=False))

print("\nSaved:", output_path)
print("Integration test completed!")
