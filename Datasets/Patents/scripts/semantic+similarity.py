import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Find processed patent dataset
PATENTS_DIR = Path(__file__).resolve().parents[1]
DATASET_FILE = PATENTS_DIR / "processed" / "patents_cleaned_2000.json"

if not DATASET_FILE.exists():
    raise FileNotFoundError(
        "Could not find patents_cleaned_2000.json in Datasets/Patents/processed/"
    )

file = DATASET_FILE

print("Using dataset:", file)

df = pd.read_json(file)

# Automatically find a suitable text column
possible_columns = [
    "text",
    "abstract",
    "description",
    "claims",
    "title",
    "patent_text",
    "nlp_text"
]

text_column = None

for col in possible_columns:
    if col in df.columns:
        text_column = col
        break

if text_column is None:
    raise ValueError(
        f"No suitable text column found.\nAvailable columns:\n{list(df.columns)}"
    )

print("Using text column:", text_column)

df[text_column] = df[text_column].fillna("")

# Load semantic model
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating patent semantic embeddings...")

embeddings = model.encode(
    df[text_column].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

# Test query
query = "machine learning system for detecting patent similarity"

query_embedding = model.encode(
    [query],
    normalize_embeddings=True
)

# Cosine similarity
similarities = cosine_similarity(
    query_embedding,
    embeddings
).flatten()

df["semantic_similarity"] = similarities

# Rank results
results = df.sort_values(
    by="semantic_similarity",
    ascending=False
)

print("\nTop 10 Patent Semantic Similarity Results:\n")

for _, row in results.head(10).iterrows():
    print(
        f"{row.get('title', row.get('patent_title', 'N/A'))} | "
        f"Similarity: {row['semantic_similarity']:.4f}"
    )