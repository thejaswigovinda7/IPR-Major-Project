from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
DESIGN_DIR = DATASETS_DIR / "Design Rights"
import pandas as pd
import glob
import os

# --------------------------------------------------
# 1. Input files
# --------------------------------------------------

basic_file = DESIGN_DIR / "Processed" / "design_basic_2000.csv"

files = glob.glob(
    str(DESIGN_DIR / "Raw" / "**" / "ID_application_description_*.csv"),
    recursive=True,
)

print("Description files found:")
print(files)

if not files:
    print("Description file not found.")
    exit()

description_file = files[0]

# --------------------------------------------------
# 2. Read basic dataset
# --------------------------------------------------

basic_df = pd.read_csv(
    basic_file,
    dtype=str,
    low_memory=False
)

print("\nBasic dataset rows:", len(basic_df))

# --------------------------------------------------
# 3. Read description dataset
# --------------------------------------------------

description_df = pd.read_csv(
    description_file,
    sep="|",
    dtype=str,
    low_memory=False,
    on_bad_lines="skip",
    encoding="utf-8-sig"
)

print("Description dataset columns:", len(description_df.columns))

# --------------------------------------------------
# 4. Find columns automatically
# --------------------------------------------------

def find_column(keyword):
    matches = [
        col for col in description_df.columns
        if keyword.lower() in col.lower()
    ]

    if matches:
        print(f"Found {keyword}: {matches[0]}")
        return matches[0]

    print(f"NOT FOUND: {keyword}")
    return None


application_col = find_column("Application Number")
description_col = find_column("Design Description")

if application_col is None or description_col is None:
    print("\nRequired column not found.")
    exit()

# --------------------------------------------------
# 5. Keep required columns
# --------------------------------------------------

description_df = description_df[
    [application_col, description_col]
].copy()

description_df.columns = [
    "application_number",
    "design_description"
]

# --------------------------------------------------
# 6. Clean application number
# --------------------------------------------------

description_df["application_number"] = (
    description_df["application_number"]
    .astype(str)
    .str.strip()
)

# --------------------------------------------------
# 7. Combine multiple descriptions
# --------------------------------------------------

description_df["design_description"] = (
    description_df["design_description"]
    .fillna("")
    .astype(str)
    .str.strip()
)

description_df = (
    description_df
    .groupby("application_number", as_index=False)
    ["design_description"]
    .apply(lambda x: " ".join(
        value for value in x if value
    ))
)

# --------------------------------------------------
# 8. Join with basic dataset
# --------------------------------------------------

merged_df = basic_df.merge(
    description_df,
    on="application_number",
    how="left"
)

# --------------------------------------------------
# 9. Fill missing descriptions
# --------------------------------------------------

merged_df["design_description"] = (
    merged_df["design_description"]
    .fillna("")
)

# --------------------------------------------------
# 10. Save
# --------------------------------------------------

output_file = (
    DESIGN_DIR / "Processed" / "design_with_description_2000.csv"
)

merged_df.to_csv(
    output_file,
    index=False
)

# --------------------------------------------------
# 11. Verification
# --------------------------------------------------

print("\n====================================")
print("DESCRIPTION JOIN COMPLETED")
print("====================================")

print("Output:", output_file)
print("Rows:", len(merged_df))
print("Columns:", len(merged_df.columns))

print(
    "\nDescriptions available:",
    (merged_df["design_description"] != "").sum()
)

print(
    "Descriptions missing:",
    (merged_df["design_description"] == "").sum()
)

print("\nFirst 5 descriptions:")
print(
    merged_df[
        ["application_number", "design_title",
         "design_description"]
    ].head().to_string(index=False)
)