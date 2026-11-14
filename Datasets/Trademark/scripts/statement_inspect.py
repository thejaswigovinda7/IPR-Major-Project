from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import pandas as pd

file = TRADEMARK_DIR / "Raw" / "statement_raw" / "statement.csv"
# If your folder/file name is different, adjust this path.

df = pd.read_csv(file, nrows=5, dtype=str)

print("Columns:")
for col in df.columns:
    print(col)

print("\nFirst 5 rows:")
print(df)