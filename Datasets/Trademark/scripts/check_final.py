from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import pandas as pd

file = TRADEMARK_DIR / "Processed" / "trademark_clean2.csv"

df = pd.read_csv(file, dtype=str)

print("\n==============================")
print("TRADEMARK DATASET VALIDATION")
print("==============================")

# Basic information
print("\nTotal rows:", len(df))
print("Total columns:", len(df.columns))

print("\nColumns:")
for col in df.columns:
    print("-", col)

# Duplicate serial numbers
duplicates = df["serial_no"].duplicated().sum()

print("\nDuplicate serial numbers:", duplicates)

# Missing values
print("\nMissing values:")
missing = df.isna().sum()

for col, count in missing.items():
    print(f"{col}: {count}")

# Empty values
print("\nEmpty values:")
for col in df.columns:
    empty = (
        df[col].fillna("")
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )
    print(f"{col}: {empty}")

# Important fields
print("\n==============================")
print("IMPORTANT FIELD COVERAGE")
print("==============================")

important = [
    "serial_no",
    "mark_id_char",
    "nice_class",
    "goods_services",
    "owner"
]

for col in important:
    if col in df.columns:
        valid = (
            df[col].fillna("")
            .astype(str)
            .str.strip()
            .ne("")
            .sum()
        )

        percentage = (valid / len(df)) * 100

        print(
            f"{col}: {valid}/{len(df)} "
            f"({percentage:.2f}%)"
        )

# Show first 10 records
print("\n==============================")
print("FIRST 10 RECORDS")
print("==============================")

print(
    df[
        [
            "serial_no",
            "mark_id_char",
            "nice_class",
            "goods_services",
            "owner"
        ]
    ].head(10).to_string(index=False)
)

print("\n==============================")
print("VALIDATION COMPLETE")
print("==============================")