from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
DESIGN_DIR = DATASETS_DIR / "Design Rights"
import pandas as pd
import glob

files = glob.glob(
    str(DESIGN_DIR / "Raw" / "**" / "ID_application_class*.csv"),
    recursive=True,
)

print("Files found:")
print(files)

if files:

    df = pd.read_csv(
    files[0],
    nrows=5,
    dtype=str,
    low_memory=False,
    on_bad_lines="skip"
)

    print("\nColumns:")
    for col in df.columns:
        print(col)

    print("\nShape (sample):", df.shape)