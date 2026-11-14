from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import pandas as pd
import re
import unicodedata

INPUT_FILE = TRADEMARK_DIR / "Processed" / "trademark_clean2.csv"
OUTPUT_FILE = TRADEMARK_DIR / "Processed" / "trademark_preprocessed_2000.csv"


# -----------------------------------------
# Text preprocessing function
# -----------------------------------------

def preprocess_text(text):
    if pd.isna(text):
        return ""

    text = str(text)

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Convert to lowercase
    text = text.lower()

    # Replace punctuation/special characters with spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# -----------------------------------------
# Load cleaned dataset
# -----------------------------------------

df = pd.read_csv(INPUT_FILE, dtype=str)

print("\n==============================")
print("NLP PREPROCESSING")
print("==============================")

print("Input records:", len(df))


# -----------------------------------------
# 1. Trademark name
# -----------------------------------------

df["name_processed"] = (
    df["trademark_name"]
    .fillna("")
    .apply(preprocess_text)
)


# -----------------------------------------
# 2. Goods / Services
# -----------------------------------------

df["goods_services_processed"] = (
    df["goods_services"]
    .fillna("")
    .apply(preprocess_text)
)


# -----------------------------------------
# 3. Create NLP text
# -----------------------------------------

df["nlp_text"] = (
    df["name_processed"] + " " +
    df["goods_services_processed"]
).str.strip()


# -----------------------------------------
# 4. Clean Nice Class
# -----------------------------------------

df["nice_class_processed"] = (
    df["nice_class"]
    .fillna("")
    .astype(str)
    .str.replace(r"\.0$", "", regex=True)
    .str.replace(r"\s+", "", regex=True)
)


# -----------------------------------------
# 5. Remove completely empty NLP records
# -----------------------------------------

before = len(df)

df = df[
    df["nlp_text"].fillna("").str.strip().ne("")
].copy()

removed = before - len(df)

print("Empty NLP records removed:", removed)


# -----------------------------------------
# 6. Remove duplicate NLP records
# -----------------------------------------

before_duplicates = len(df)

df = df.drop_duplicates(
    subset=["serial_no"],
    keep="first"
).copy()

duplicates_removed = before_duplicates - len(df)

print("Duplicate records removed:", duplicates_removed)


# -----------------------------------------
# 7. Create token counts
# -----------------------------------------

df["name_token_count"] = (
    df["name_processed"]
    .str.split()
    .str.len()
)

df["goods_services_token_count"] = (
    df["goods_services_processed"]
    .str.split()
    .str.len()
)

df["nlp_token_count"] = (
    df["nlp_text"]
    .str.split()
    .str.len()
)


# -----------------------------------------
# 8. Save final NLP dataset
# -----------------------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# -----------------------------------------
# Summary
# -----------------------------------------

print("\n==============================")
print("PREPROCESSING COMPLETE")
print("==============================")

print("Final records:", len(df))
print("Final columns:", len(df.columns))

print("\nCreated:")
print(OUTPUT_FILE)

print("\nNLP fields:")
print("- name_processed")
print("- goods_services_processed")
print("- nlp_text")
print("- nice_class_processed")
print("- name_token_count")
print("- goods_services_token_count")
print("- nlp_token_count")

print("\nSample:")
print(
    df[
        [
            "serial_no",
            "trademark_name",
            "name_processed",
            "nice_class_processed",
            "goods_services_processed",
            "nlp_text"
        ]
    ].head(10).to_string(index=False)
)

print("\n==============================")