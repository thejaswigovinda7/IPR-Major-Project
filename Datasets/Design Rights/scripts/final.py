from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
DESIGN_DIR = DATASETS_DIR / "Design Rights"
import pandas as pd
import glob
import os
import re
import unicodedata

# ============================================================
# SETTINGS
# ============================================================

OUTPUT_FILE = (
    DESIGN_DIR / "Processed" / "design_final_2000.csv"
)

N_RECORDS = 2000


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_file(pattern):
    files = glob.glob(pattern, recursive=True)

    if not files:
        print("NOT FOUND:", pattern)
        return None

    print("Found:", files[0])
    return files[0]


def find_column(df, keyword):
    matches = [
        col for col in df.columns
        if keyword.lower() in col.lower()
    ]

    if matches:
        return matches[0]

    return None


def clean_text(value):
    if pd.isna(value):
        return ""

    value = str(value)

    # Unicode normalization
    value = unicodedata.normalize("NFKC", value)

    # Lowercase
    value = value.lower()

    # Replace non-alphanumeric characters
    value = re.sub(r"[^a-z0-9\s]", " ", value)

    # Normalize spaces
    value = re.sub(r"\s+", " ", value)

    return value.strip()


def combine_unique(values):
    result = []

    for value in values:
        if pd.isna(value):
            continue

        value = str(value).strip()

        if value and value not in result:
            result.append(value)

    return "; ".join(result)


# ============================================================
# 1. FIND RAW FILES
# ============================================================

main_file = find_file(
    DESIGN_DIR / "Raw" / "**/ID_application_main_*.csv"
)

description_file = find_file(
    DESIGN_DIR / "Raw" / "**/ID_application_description_*.csv"
)

classification_file = find_file(
    DESIGN_DIR / "Raw" / "**/ID_application_classification_*.csv"
)

image_file = find_file(
    DESIGN_DIR / "Raw" / "**/ID_application_image_*.csv"
)

if not main_file or not description_file or not classification_file:
    print("\nRequired raw dataset not found.")
    exit()


# ============================================================
# 2. READ MAIN DATASET
# ============================================================

print("\nReading main dataset...")

main_df = pd.read_csv(
    main_file,
    sep="|",
    dtype=str,
    low_memory=False,
    on_bad_lines="skip",
    encoding="utf-8-sig"
)

print("Main rows:", len(main_df))


# ============================================================
# 3. FIND MAIN COLUMNS
# ============================================================

application_col = find_column(
    main_df,
    "Application Number"
)

status_code_col = find_column(
    main_df,
    "Design Current Status Code"
)

status_col = find_column(
    main_df,
    "Design Status"
)

title_col = find_column(
    main_df,
    "Design Title"
)

filing_country_code_col = find_column(
    main_df,
    "Filing Country Code"
)

filing_country_col = find_column(
    main_df,
    "Filing Country"
)

registration_number_col = find_column(
    main_df,
    "Registration Number"
)

graphical_images_col = find_column(
    main_df,
    "Total Graphical"
)

total_designs_col = find_column(
    main_df,
    "Total Number of Designs"
)

filing_date_col = find_column(
    main_df,
    "Filing Date"
)

publication_date_col = find_column(
    main_df,
    "Publication Date"
)

registration_date_col = find_column(
    main_df,
    "Registration Date"
)

if application_col is None:
    print("Application Number not found.")
    exit()


# ============================================================
# 4. CREATE BASIC MAIN DATASET
# ============================================================

main_columns = {
    application_col: "application_number",
    status_code_col: "status_code",
    status_col: "status",
    title_col: "design_title",
    filing_country_code_col: "filing_country_code",
    filing_country_col: "filing_country",
    registration_number_col: "registration_number",
    graphical_images_col: "total_graphical_images",
    total_designs_col: "total_designs",
    filing_date_col: "filing_date",
    publication_date_col: "publication_date",
    registration_date_col: "registration_date"
}

main_columns = {
    old: new
    for old, new in main_columns.items()
    if old is not None
}

main_df = main_df[list(main_columns.keys())].copy()

main_df.rename(
    columns=main_columns,
    inplace=True
)

main_df["application_number"] = (
    main_df["application_number"]
    .astype(str)
    .str.strip()
)

main_df = main_df[
    main_df["application_number"].notna()
    & (main_df["application_number"] != "")
    & (main_df["application_number"] != "nan")
]

main_df = main_df.drop_duplicates(
    subset=["application_number"]
)

# Take testing sample
main_df = main_df.head(N_RECORDS)

print(
    "Selected applications:",
    len(main_df)
)


# ============================================================
# 5. READ DESCRIPTION DATASET
# ============================================================

print("\nReading description dataset...")

description_df = pd.read_csv(
    description_file,
    sep="|",
    dtype=str,
    low_memory=False,
    on_bad_lines="skip",
    encoding="utf-8-sig"
)

desc_application_col = find_column(
    description_df,
    "Application Number"
)

desc_text_col = find_column(
    description_df,
    "Design Description"
)

if desc_application_col and desc_text_col:

    description_df = description_df[
        [
            desc_application_col,
            desc_text_col
        ]
    ].copy()

    description_df.columns = [
        "application_number",
        "design_description"
    ]

    description_df["application_number"] = (
        description_df["application_number"]
        .astype(str)
        .str.strip()
    )

    description_df["design_description"] = (
        description_df["design_description"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    description_df = (
        description_df
        .groupby("application_number", as_index=False)
        ["design_description"]
        .agg(combine_unique)
    )

else:
    print("Description columns not found.")
    description_df = pd.DataFrame(
        columns=[
            "application_number",
            "design_description"
        ]
    )


# ============================================================
# 6. READ CLASSIFICATION DATASET
# ============================================================

print("\nReading classification dataset...")

classification_df = pd.read_csv(
    classification_file,
    sep="|",
    dtype=str,
    low_memory=False,
    on_bad_lines="skip",
    encoding="utf-8-sig"
)

class_application_col = find_column(
    classification_df,
    "Application Number"
)

classification_number_col = find_column(
    classification_df,
    "Classification Number"
)

classification_primary_col = find_column(
    classification_df,
    "Classification Primary"
)

classification_sub_col = find_column(
    classification_df,
    "Classification Sub"
)

product_description_col = find_column(
    classification_df,
    "Product Description"
)

class_columns = {
    class_application_col: "application_number",
    classification_number_col: "classification_number",
    classification_primary_col: "classification_primary",
    classification_sub_col: "classification_sub",
    product_description_col: "product_description"
}

class_columns = {
    old: new
    for old, new in class_columns.items()
    if old is not None
}

classification_df = classification_df[
    list(class_columns.keys())
].copy()

classification_df.rename(
    columns=class_columns,
    inplace=True
)

classification_df["application_number"] = (
    classification_df["application_number"]
    .astype(str)
    .str.strip()
)

for col in [
    "classification_number",
    "classification_primary",
    "classification_sub",
    "product_description"
]:
    if col in classification_df.columns:
        classification_df[col] = (
            classification_df[col]
            .fillna("")
            .astype(str)
            .str.strip()
        )

aggregation = {}

for col in [
    "classification_number",
    "classification_primary",
    "classification_sub",
    "product_description"
]:
    if col in classification_df.columns:
        aggregation[col] = combine_unique

classification_df = (
    classification_df
    .groupby("application_number", as_index=False)
    .agg(aggregation)
)


# ============================================================
# 7. JOIN ALL TEXTUAL DATA
# ============================================================

print("\nJoining datasets...")

final_df = main_df.merge(
    description_df,
    on="application_number",
    how="left"
)

final_df = final_df.merge(
    classification_df,
    on="application_number",
    how="left"
)

# Fill missing values
for col in final_df.columns:
    final_df[col] = final_df[col].fillna("")


# ============================================================
# 8. CLEAN TEXT
# ============================================================

print("\nCleaning text...")

final_df["design_title_clean"] = (
    final_df["design_title"]
    .apply(clean_text)
)

final_df["design_description_clean"] = (
    final_df["design_description"]
    .apply(clean_text)
)

final_df["product_description_clean"] = (
    final_df["product_description"]
    .apply(clean_text)
)

# Combined text for TF-IDF
final_df["nlp_text"] = (
    final_df["design_title_clean"]
    + " "
    + final_df["design_description_clean"]
    + " "
    + final_df["product_description_clean"]
).str.strip()


# ============================================================
# 9. TOKEN COUNTS
# ============================================================

final_df["title_token_count"] = (
    final_df["design_title_clean"]
    .str.split()
    .str.len()
)

final_df["description_token_count"] = (
    final_df["design_description_clean"]
    .str.split()
    .str.len()
)

final_df["product_token_count"] = (
    final_df["product_description_clean"]
    .str.split()
    .str.len()
)

final_df["nlp_token_count"] = (
    final_df["nlp_text"]
    .str.split()
    .str.len()
)


# ============================================================
# 10. FINAL DUPLICATE CHECK
# ============================================================

final_df = final_df.drop_duplicates(
    subset=["application_number"]
)

# Keep exactly the testing sample size if available
final_df = final_df.head(N_RECORDS)


# ============================================================
# 11. SAVE FINAL DATASET
# ============================================================

os.makedirs(
    DESIGN_DIR / "Processed",
    exist_ok=True
)

final_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 12. VALIDATION
# ============================================================

print("\n============================================")
print("FINAL DESIGN DATASET CREATED")
print("============================================")

print("Output:", OUTPUT_FILE)
print("Rows:", len(final_df))
print("Columns:", len(final_df.columns))

print(
    "\nDuplicate application numbers:",
    final_df["application_number"].duplicated().sum()
)

for col in [
    "design_title",
    "design_description",
    "product_description",
    "classification_number",
    "nlp_text"
]:

    if col in final_df.columns:

        available = (
            final_df[col]
            .astype(str)
            .str.strip()
            .ne("")
            .sum()
        )

        print(
            f"{col}: "
            f"{available}/{len(final_df)} available"
        )

print("\nFinal columns:")

for col in final_df.columns:
    print("-", col)

print("\nFirst 5 records:")

print(
    final_df.head().to_string(index=False)
)

print("\n============================================")
print("DONE")
print("============================================")