
from pathlib import Path
import json
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "data" / "1. all_blocks.xlsx"
OUTPUT_FILE = PROJECT_DIR / "outputs" / "sp_tasks.json"

ALTERNATIVES = ["A", "B", "C", "NONE"]
TIME_COLS = ["TTIME_2H", "TTIME_12H", "TTIME_24H"]

ATTRIBUTES = [
    "DNS_B", "DNS_A",
    "MSA_P", "MSA_F",
    "WIFI_B", "WIFI_H",
    "PERF_A", "PERF_F",
    "ENG_B", "ENG_F",
    "ENV_2", "ENV_3",
    "CTSA_A"
]


def extract_tasks():
    # 1. Read survey question attributes only
    cols = [
        "ID", "CSET",
        *ALTERNATIVES,
        *TIME_COLS,
        *ATTRIBUTES
    ]

    df = pd.read_excel(INPUT_FILE, usecols=cols)

    # 2. Identify block, question, and alternative
    df["block"] = (
        df["ID"].astype(str).str.split("_").str[0].astype(int)
    )
    df["cset"] = df["CSET"].astype(int)

    if not df[ALTERNATIVES].sum(axis=1).eq(1).all():
        raise ValueError("Invalid alternative indicators")

    df["alternative"] = df[ALTERNATIVES].idxmax(axis=1)

    # 3. Check that repeated question attributes agree
    keys = ["block", "cset", "alternative"]

    variation = (
        df.groupby(keys)[ATTRIBUTES + TIME_COLS]
        .nunique(dropna=False)
    )

    if (variation > 1).any().any():
        raise ValueError("Inconsistent attributes within a task")

    # 4. Remove repeated respondent-level records
    unique = df.drop_duplicates(subset=keys).copy()

    if len(unique) != 54 * 4:
        raise ValueError(
            f"Expected 216 alternative rows, got {len(unique)}"
        )

    # 5. Convert to Generator-compatible task format
    tasks = []

    for (block, cset), group in unique.groupby(
        ["block", "cset"], sort=True
    ):
        group = group.set_index("alternative")

        if set(group.index) != set(ALTERNATIVES):
            raise ValueError(f"Missing alternative: {block}, {cset}")

        time_values = group[TIME_COLS].astype(int)

        if not (time_values.sum(axis=1) == 1).all():
            raise ValueError("Invalid time indicators")

        if not (time_values == time_values.iloc[0]).all().all():
            raise ValueError("Inconsistent time condition")

        time_col = time_values.loc["A"].idxmax()
        time_code = time_col.replace("TTIME_", "")

        airport_options = []

        for alt in ["A", "B", "C"]:
            attributes = {
                name: int(group.loc[alt, name])
                for name in ATTRIBUTES
            }
            airport_options.append(attributes)

        # NONE has no airport attributes
        airport_options.append({})

        tasks.append({
            "task_id": f"B{block}_Q{cset}",
            "block": int(block),
            "cset": int(cset),
            "time_code": time_code,
            "alternatives": airport_options
        })

    if len(tasks) != 54:
        raise ValueError(f"Expected 54 tasks, got {len(tasks)}")

    # 6. Save the task catalog
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=2)

    print("Task extraction completed!")
    print("Total tasks:", len(tasks))
    print("Time conditions:")
    print(pd.Series(
        [task["time_code"] for task in tasks]
    ).value_counts().sort_index())
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    extract_tasks()
