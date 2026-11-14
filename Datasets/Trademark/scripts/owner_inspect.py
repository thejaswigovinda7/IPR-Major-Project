from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import pandas as pd

file = TRADEMARK_DIR / "Raw" / "owner_raw" / "owner.csv"

df = pd.read_csv(
    file,
    dtype=str,
    nrows=5,
    on_bad_lines="skip"
)

print("Columns:")
print(df.columns.tolist())

print("\nSample:")
print(df.head().to_string())