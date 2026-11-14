from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import pandas as pd
import re

INPUT_FILE = TRADEMARK_DIR / "Processed" / "trademark_clean1.csv"
OUTPUT_FILE = TRADEMARK_DIR / "Processed" / "trademark_clean2.csv"

# Load dataset
df = pd.read_csv(INPUT_FILE, dtype=str)

print("\n==============================")
print("TRADEMARK DATA CLEANING")
print("==============================")

# --------------------------------------------------
# 1. Clean trademark name
# --------------------------------------------------

def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text).upper()
    text = text.strip()
    text = re.sub(r"\s+", " ", text)

    return text


df["trademark_name"] = df["mark_id_char"].apply(clean_text)

# --------------------------------------------------
# 2. Clean goods/services
# --------------------------------------------------

df["goods_services"] = (
    df["goods_services"]
    .fillna("")
    .apply(clean_text)
)

# --------------------------------------------------
# 3. Clean Nice Class
# --------------------------------------------------

df["nice_class"] = (
    df["nice_class"]
    .fillna("")
    .astype(str)
    .str.replace(r"\.0$", "", regex=True)
    .str.replace(r"\s+", "", regex=True)
)

# --------------------------------------------------
# 4. Clean owner
# --------------------------------------------------

df["owner"] = (
    df["owner"]
    .fillna("")
    .apply(clean_text)
)

# --------------------------------------------------
# 5. Clean dates
# --------------------------------------------------

for column in [
    "filing_dt",
    "registration_dt",
    "cfh_status_dt"
]:
    df[column] = pd.to_datetime(
        df[column],
        errors="coerce"
    ).dt.strftime("%Y-%m-%d")

# Replace invalid date NaN with empty
for column in [
    "filing_dt",
    "registration_dt",
    "cfh_status_dt"
]:
    df[column] = df[column].fillna("")

# --------------------------------------------------
# 6. Create readable status
# --------------------------------------------------

status_mapping = {
    "700": "Registered",
    "710": "Cancelled - Section 8",
    "711": "Cancelled - Section 7(d)",
    "713": "Cancelled - Section 18",
    "780": "Cancellation Terminated",
    "790": "Cancellation Pending",
    "800": "Renewed",
    "900": "Expired"
}

df["status"] = (
    df["cfh_status_cd"]
    .map(status_mapping)
    .fillna("Other / Unknown")
)

# --------------------------------------------------
# 7. Create combined text for NLP
# --------------------------------------------------

df["combined_text"] = (
    df["trademark_name"] + " " +
    df["goods_services"]
).str.strip()

# --------------------------------------------------
# 8. Remove exact duplicate records
# --------------------------------------------------

before = len(df)

df = df.drop_duplicates(
    subset=["serial_no"],
    keep="first"
)

after = len(df)

print("\nDuplicate records removed:", before - after)

# --------------------------------------------------
# 9. Save cleaned dataset
# --------------------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n==============================")
print("CLEANING COMPLETE")
print("==============================")

print("Records:", len(df))
print("Columns:", len(df.columns))

print("\nOutput file:")
print(OUTPUT_FILE)

print("\nImportant fields:")
print(
    df[
        [
            "serial_no",
            "trademark_name",
            "nice_class",
            "goods_services",
            "owner",
            "status",
            "combined_text"
        ]
    ].head(10).to_string(index=False)
)

print("\n==============================")