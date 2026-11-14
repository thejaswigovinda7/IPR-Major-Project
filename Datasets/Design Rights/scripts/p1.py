from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
DESIGN_DIR = DATASETS_DIR / "Design Rights"
import pandas as pd
import glob
import os

# --------------------------------------------------
# 1. Find input file
# --------------------------------------------------

files = glob.glob(
    str(DESIGN_DIR / "Raw" / "**" / "ID_application_main_*.csv"),
    recursive=True,
)

print("Files found:")
print(files)

if not files:
    print("No file found.")
    exit()

input_file = files[0]

# --------------------------------------------------
# 2. Read CSV
# --------------------------------------------------

df = pd.read_csv(
    input_file,
    sep="|",
    dtype=str,
    low_memory=False,
    on_bad_lines="skip",
    encoding="utf-8-sig"
)

print("\nTotal columns found:", len(df.columns))

# --------------------------------------------------
# 3. Find required columns automatically
# --------------------------------------------------

def find_column(keyword):
    matches = [
        col for col in df.columns
        if keyword.lower() in col.lower()
    ]

    if matches:
        print(f"Found {keyword}: {matches[0]}")
        return matches[0]

    print(f"NOT FOUND: {keyword}")
    return None


application_col = find_column("Application Number")
status_code_col = find_column("Design Current Status Code")
status_col = find_column("Design Status")
title_col = find_column("Design Title")
filing_country_code_col = find_column("Filing Country Code")
filing_country_col = find_column("Filing Country")
registration_number_col = find_column("Registration Number")
graphical_images_col = find_column("Total Graphical")
total_designs_col = find_column("Total Number of Designs")
filing_date_col = find_column("Filing Date")
publication_date_col = find_column("Publication Date")
registration_date_col = find_column("Registration Date")

# --------------------------------------------------
# 4. Check application number
# --------------------------------------------------

if application_col is None:
    print("\nERROR: Application Number column was not found.")
    print("\nActual columns in the dataset:")

    for col in df.columns:
        print(repr(col))

    exit()

# --------------------------------------------------
# 5. Build clean dataset
# --------------------------------------------------

column_map = {
    application_col: "application_number",
    status_code_col: "status_code",
    status_col: "status",
    title_col: "design_title",
    filing_country_code_col: "filing_country_code",
    filing_country_col: "filing_country",
    registration_number_col: "registration_number",
    graphical_images_col: "total_graphical_images",
    total_designs_col: "total_designs",
    filing_date_col: "filing_date",
    publication_date_col: "publication_date",
    registration_date_col: "registration_date"
}

# Remove columns that were not found
column_map = {
    old: new
    for old, new in column_map.items()
    if old is not None
}

df = df[list(column_map.keys())].copy()

df.rename(columns=column_map, inplace=True)

# --------------------------------------------------
# 6. Clean application numbers
# --------------------------------------------------

df["application_number"] = (
    df["application_number"]
    .astype(str)
    .str.strip()
)

df = df[
    df["application_number"].notna()
    & (df["application_number"] != "")
    & (df["application_number"] != "nan")
]

df = df.drop_duplicates(
    subset=["application_number"]
)

# --------------------------------------------------
# 7. Take first 2,000 records
# --------------------------------------------------

df = df.head(2000)

# --------------------------------------------------
# 8. Save
# --------------------------------------------------

output_file = (
    DESIGN_DIR / "Processed" / "design_basic_2000.csv"
)

os.makedirs(
    DESIGN_DIR / "Processed",
    exist_ok=True
)

df.to_csv(
    output_file,
    index=False
)

# --------------------------------------------------
# 9. Verification
# --------------------------------------------------

print("\n====================================")
print("DESIGN DATASET CREATED")
print("====================================")

print("Output:", output_file)
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nFinal columns:")

for col in df.columns:
    print("-", col)

print("\nFirst 5 records:")
print(df.head())