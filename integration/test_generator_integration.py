
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd

# Project and generator paths
PROJECT_DIR = Path(__file__).resolve().parent
GENERATOR_DIR = Path(os.environ.get("SURVEY_WORK", PROJECT_DIR.parent / "outputs/course")) / "Response_Generator_Handoff"

if not (GENERATOR_DIR / "response_generator.py").exists():
    raise FileNotFoundError(
        f"Generator folder not found: {GENERATOR_DIR}"
    )

sys.path.insert(0, str(GENERATOR_DIR))

from response_generator import (
    ResponseGenerator,
    ATTRIBUTES,
    ALTERNATIVES,
    PERSON_FIELDS,
)

# 1. Load one mapped Nemotron respondent
data_path = GENERATOR_DIR.parent / "nemotron_mapped.csv"
df = pd.read_csv(data_path, nrows=1)

row = df.iloc[0]
person = {key: int(row[key]) for key in PERSON_FIELDS}

print("Respondent:", row["uuid"])
print("Profile:", person)

# 2. Create an example SP choice task
# This is a test task, not an actual survey question.
a = {key: 0 for key in ATTRIBUTES}
b = a.copy()
c = a.copy()

a["MSA_F"] = 1
b["DNS_A"] = 1
c["WIFI_H"] = 1

task = [a, b, c, {}]
context = "transfer"

# 3. Initialize the two response generators
mnl = ResponseGenerator("mnl")
mmnl = ResponseGenerator("mmnl")

response_rng = np.random.default_rng(2026)
taste_rng = np.random.default_rng(42)

# Draw one persistent taste vector for this MMNL respondent
taste = mmnl.draw_person_taste(taste_rng)

# 4. Generate MNL response
mnl_choice, mnl_probs = mnl.sample_response(
    task, context, person, response_rng
)

# 5. Generate MMNL response
mmnl_choice, mmnl_probs = mmnl.sample_response(
    task, context, person, response_rng, taste=taste
)

# 6. Print results
print("\nMNL results")
print(dict(zip(ALTERNATIVES, np.round(mnl_probs, 4))))
print("Selected:", mnl_choice)

print("\nMMNL results")
print(dict(zip(ALTERNATIVES, np.round(mmnl_probs, 4))))
print("Selected:", mmnl_choice)

assert np.isclose(mnl_probs.sum(), 1.0)
assert np.isclose(mmnl_probs.sum(), 1.0)

print("\nGenerator integration test passed!")
