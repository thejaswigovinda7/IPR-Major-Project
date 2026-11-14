from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import pandas as pd

# Existing 2,000 trademark dataset
trademarks = pd.read_csv(
    TRADEMARK_DIR / "Processed" / "trademark_with_class_statement.csv",
    dtype=str
)

serial_numbers = set(trademarks["serial_no"].dropna())

print("Target trademarks:", len(serial_numbers))

# Store matching owner records
matches = []

# Read the huge owner file in chunks
for chunk in pd.read_csv(
    TRADEMARK_DIR / "Raw" / "owner_raw" / "owner.csv",
    usecols=[
        "serial_no",
        "own_name",
        "own_type_cd",
        "own_addr_country_cd"
    ],
    dtype=str,
    chunksize=100000,
    low_memory=False,
    on_bad_lines="skip"
):
    
    matched = chunk[
        chunk["serial_no"].isin(serial_numbers)
    ]

    if not matched.empty:
        matches.append(matched)

    print("Checked:", len(chunk), "rows")

print("\nFinished scanning owner dataset.")

# Combine matching records
owners = pd.concat(matches, ignore_index=True)

# Remove empty owner names
owners = owners[
    owners["own_name"].notna() &
    owners["own_name"].str.strip().ne("")
]

# Remove duplicate owner records
owners = owners.drop_duplicates(
    subset=["serial_no", "own_name"]
)

# If a trademark has multiple owners,
# combine them into one field.
owners_grouped = (
    owners.groupby("serial_no")
    .agg(
        owner=("own_name", lambda x: "; ".join(dict.fromkeys(x))),
        owner_type=("own_type_cd", lambda x: "; ".join(dict.fromkeys(x.dropna()))),
        owner_country=("own_addr_country_cd", lambda x: "; ".join(dict.fromkeys(x.dropna())))
    )
    .reset_index()
)

# Merge owner information with our existing dataset
result = trademarks.merge(
    owners_grouped,
    on="serial_no",
    how="left"
)

# Save final dataset
result.to_csv(
    TRADEMARK_DIR / "Processed" / "trademark_clean1.csv",
    index=False
)

print("\n==============================")
print("DONE!")
print("==============================")
print("Total trademarks:", len(result))
print("With owner:", result["owner"].notna().sum())
print("Saved as: trademark_clean1.csv")