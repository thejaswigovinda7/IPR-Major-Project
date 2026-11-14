from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import pandas as pd

file = TRADEMARK_DIR / "Raw" / "case_file_raw/case_file.csv"

columns = [
    "serial_no",
    "mark_id_char",
    "filing_dt",
    "registration_dt",
    "cfh_status_cd",
    "cfh_status_dt",
    "registration_no"
]

records = []

for chunk in pd.read_csv(
    file,
    usecols=columns,
    chunksize=100000,
    dtype=str,
    low_memory=False,
    on_bad_lines="skip"
):

    valid = chunk[
        chunk["mark_id_char"].notna() &
        chunk["mark_id_char"].str.strip().ne("")
    ]

    records.append(valid)

    current_count = sum(len(x) for x in records)

    print("Collected:", current_count)

    if current_count >= 2000:
        break

result = pd.concat(records).head(2000)

result.to_csv(TRADEMARK_DIR / "Processed" / "trademark_basic_2000.csv", index=False)

print("\nDone!")
print("Saved:", len(result), "records")
print("File: trademark_basic_2000.csv")