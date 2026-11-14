from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import pandas as pd

# Our existing 2,000 trademark dataset
trademarks = pd.read_csv(
    TRADEMARK_DIR / "Processed" / "trademark_with_class.csv",
    dtype=str
)

# Serial numbers from our 2,000 records
serial_numbers = set(
    trademarks["serial_no"].dropna()
)

matches = []

# Large statement dataset
for chunk in pd.read_csv(
    TRADEMARK_DIR / "Raw" / "statement_raw" / "statement.csv",
    dtype=str,
    chunksize=100000,
    on_bad_lines="skip"
):

    # Keep only statements belonging to our 2,000 trademarks
    matched = chunk[
        chunk["serial_no"].isin(serial_numbers)
    ]

    if not matched.empty:
        matches.append(
            matched[
                ["serial_no", "statement_text"]
            ]
        )

    print("Checked:", len(chunk), "rows")

# Combine matching statements
statements = pd.concat(
    matches,
    ignore_index=True
)

# Remove empty statements
statements = statements[
    statements["statement_text"].notna() &
    statements["statement_text"].str.strip().ne("")
]

# A trademark can have multiple statements.
# Combine them into one Goods/Services field.
statements = (
    statements
    .groupby("serial_no")["statement_text"]
    .apply(
        lambda x: "; ".join(
            dict.fromkeys(
                s.strip() for s in x
                if s.strip()
            )
        )
    )
    .reset_index()
)

# Add Goods/Services to our trademark dataset
result = trademarks.merge(
    statements,
    on="serial_no",
    how="left"
)

# Rename for our project
result.rename(
    columns={
        "statement_text": "goods_services"
    },
    inplace=True
)

# Save
result.to_csv(
    TRADEMARK_DIR / "Processed" / "trademark_with_class_statement.csv",
    index=False
)

print("\nDone!")
print("Total trademarks:", len(result))
print(
    "With goods/services:",
    result["goods_services"].notna().sum()
)
print("Saved: trademark_with_class_statement.csv")