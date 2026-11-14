from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
DESIGN_DIR = DATASETS_DIR / "Design Rights"
import pandas as pd

file = DESIGN_DIR / "Processed" / "design_final_2000.csv"

df = pd.read_csv(file, dtype=str, low_memory=False)

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nDuplicate applications:",
      df["application_number"].duplicated().sum())

print("\nMissing values:")
print(df.isna().sum())

print("\nNLP text availability:")
print(
    "Available:",
    df["nlp_text"].notna().sum()
)

print("\nSample:")
print(
    df[
        [
            "application_number",
            "design_title",
            "design_description",
            "product_description",
            "classification_number",
            "nlp_text"
        ]
    ].head(5).to_string(index=False)
)