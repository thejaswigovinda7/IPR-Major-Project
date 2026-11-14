from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import pandas as pd

file = TRADEMARK_DIR / "Processed" / "trademark_preprocessed_2000.csv"

df = pd.read_csv(file, dtype=str)

# Search for trademarks containing "smart"
matches = df[
    df["name_processed"]
    .fillna("")
    .str.strip()
    .str.contains("smart", case=False, na=False)
]

print("\n==============================")
print("TRADEMARKS CONTAINING 'SMART'")
print("==============================")

print("Number of matches:", len(matches))
print()

print(
    matches[
        ["name_processed", "nice_class_processed", "owner", "cfh_status_cd"]
    ].to_string(index=False)
)