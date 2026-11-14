from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import pandas as pd

# Our 2,000 trademark records
trademarks = pd.read_csv(
    TRADEMARK_DIR / "Processed" / "trademark_basic_2000.csv",
    dtype=str
)

# Serial numbers we need
serial_numbers = set(trademarks["serial_no"].dropna())

matches = []

# Read the large class file in chunks
for chunk in pd.read_csv(
    TRADEMARK_DIR / "Raw" / "intl_class_raw" / "intl_class.csv",
    dtype=str,
    chunksize=100000
):
    matched = chunk[chunk["serial_no"].isin(serial_numbers)]

    if not matched.empty:
        matches.append(
            matched[["serial_no", "intl_class_cd"]]
        )

    print("Checked:", len(chunk), "rows")

# Combine all matching classes
classes = pd.concat(matches, ignore_index=True)

# If a trademark has multiple classes, combine them
classes = (
    classes
    .groupby("serial_no")["intl_class_cd"]
    .apply(lambda x: ", ".join(sorted(set(x.dropna()))))
    .reset_index()
)

# Join classes with our trademark data
result = trademarks.merge(
    classes,
    on="serial_no",
    how="left"
)

# Rename for our project
result.rename(
    columns={"intl_class_cd": "nice_class"},
    inplace=True
)

# Save
result.to_csv(
    TRADEMARK_DIR / "Processed" / "trademark_with_class.csv",
    index=False
)

print("\nDone!")
print("Records:", len(result))
print("Saved: trademark_with_class.csv")
print("With class:", result["nice_class"].notna().sum())