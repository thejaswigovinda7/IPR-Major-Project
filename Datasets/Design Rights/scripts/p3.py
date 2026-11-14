from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
DESIGN_DIR = DATASETS_DIR / "Design Rights"
import pandas as pd
import glob

# --------------------------------------------------
# 1. Input file
# --------------------------------------------------

basic_file = (
    DESIGN_DIR / "Processed" / "design_with_description_2000.csv"
)

files = glob.glob(
    str(DESIGN_DIR / "Raw" / "**" / "ID_application_classification_*.csv"),
    recursive=True,
)

print("Classification files found:")
print(files)

if not files:
    print("Classification file not found.")
    exit()

classification_file = files[0]

# --------------------------------------------------
# 2. Read current processed dataset
# --------------------------------------------------

basic_df = pd.read_csv(
    basic_file,
    dtype=str,
    low_memory=False
)

print("\nCurrent dataset rows:", len(basic_df))

# --------------------------------------------------
# 3. Read classification dataset
# --------------------------------------------------

classification_df = pd.read_csv(
    classification_file,
    sep="|",
    dtype=str,
    low_memory=False,
    on_bad_lines="skip",
    encoding="utf-8-sig"
)

print(
    "Classification dataset columns:",
    len(classification_df.columns)
)

# --------------------------------------------------
# 4. Find columns automatically
# --------------------------------------------------

def find_column(keyword):
    matches = [
        col for col in classification_df.columns
        if keyword.lower() in col.lower()
    ]

    if matches:
        print(f"Found {keyword}: {matches[0]}")
        return matches[0]

    print(f"NOT FOUND: {keyword}")
    return None


application_col = find_column("Application Number")
classification_col = find_column("Classification Number")
primary_col = find_column("Classification Primary")
sub_col = find_column("Classification Sub")
product_col = find_column("Product Description")

if application_col is None:
    print("\nApplication Number column not found.")
    exit()

# --------------------------------------------------
# 5. Select available columns
# --------------------------------------------------

columns_to_keep = [
    application_col,
    classification_col,
    primary_col,
    sub_col,
    product_col
]

columns_to_keep = [
    col for col in columns_to_keep
    if col is not None
]

classification_df = classification_df[
    columns_to_keep
].copy()

# --------------------------------------------------
# 6. Rename columns
# --------------------------------------------------

rename_map = {
    application_col: "application_number"
}

if classification_col:
    rename_map[classification_col] = "classification_number"

if primary_col:
    rename_map[primary_col] = "classification_primary"

if sub_col:
    rename_map[sub_col] = "classification_sub"

if product_col:
    rename_map[product_col] = "product_description"

classification_df.rename(
    columns=rename_map,
    inplace=True
)

# --------------------------------------------------
# 7. Clean application number
# --------------------------------------------------

classification_df["application_number"] = (
    classification_df["application_number"]
    .astype(str)
    .str.strip()
)

# --------------------------------------------------
# 8. Clean text fields
# --------------------------------------------------

for col in [
    "classification_number",
    "classification_primary",
    "classification_sub",
    "product_description"
]:
    if col in classification_df.columns:
        classification_df[col] = (
            classification_df[col]
            .fillna("")
            .astype(str)
            .str.strip()
        )

# --------------------------------------------------
# 9. Combine multiple classification records
# --------------------------------------------------

aggregation = {}

for col in [
    "classification_number",
    "classification_primary",
    "classification_sub",
    "product_description"
]:
    if col in classification_df.columns:
        aggregation[col] = lambda x: "; ".join(
            dict.fromkeys(
                value for value in x
                if value
            )
        )

classification_df = (
    classification_df
    .groupby("application_number", as_index=False)
    .agg(aggregation)
)

# --------------------------------------------------
# 10. Join with existing dataset
# --------------------------------------------------

merged_df = basic_df.merge(
    classification_df,
    on="application_number",
    how="left"
)

# --------------------------------------------------
# 11. Fill missing values
# --------------------------------------------------

for col in [
    "classification_number",
    "classification_primary",
    "classification_sub",
    "product_description"
]:
    if col in merged_df.columns:
        merged_df[col] = merged_df[col].fillna("")

# --------------------------------------------------
# 12. Save
# --------------------------------------------------

output_file = (
    DESIGN_DIR / "Processed" / "design_with_classification_2000.csv"
)

merged_df.to_csv(
    output_file,
    index=False
)

# --------------------------------------------------
# 13. Verification
# --------------------------------------------------

print("\n====================================")
print("CLASSIFICATION JOIN COMPLETED")
print("====================================")

print("Output:", output_file)
print("Rows:", len(merged_df))
print("Columns:", len(merged_df.columns))

for col in [
    "classification_number",
    "classification_primary",
    "classification_sub",
    "product_description"
]:
    if col in merged_df.columns:
        available = (
            merged_df[col].astype(str).str.strip() != ""
        ).sum()

        print(
            f"{col}: {available}/"
            f"{len(merged_df)} available"
        )

print("\nFirst 5 records:")

display_columns = [
    "application_number",
    "design_title",
    "design_description"
]

for col in [
    "classification_number",
    "classification_primary",
    "classification_sub",
    "product_description"
]:
    if col in merged_df.columns:
        display_columns.append(col)

print(
    merged_df[display_columns]
    .head()
    .to_string(index=False)
)