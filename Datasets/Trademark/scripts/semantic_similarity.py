from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Dataset
file = TRADEMARK_DIR / "Processed" / "trademark_preprocessed_2000.csv"

df = pd.read_csv(file, dtype=str, low_memory=False)

# Use preprocessed NLP text
df["nlp_text"] = df["nlp_text"].fillna("")

# Load semantic model
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating trademark semantic embeddings...")

# Generate embeddings
embeddings = model.encode(
    df["nlp_text"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

# Test query
query = "machine pistol"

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

# Rank results from highest to lowest similarity
results = df.sort_values(
    by="semantic_similarity",
    ascending=False
)

print("\n" + "=" * 65)
print("       TRADEMARK SEMANTIC SIMILARITY ANALYSIS")
print("=" * 65)

print(f"Query / Proposed Trademark : {query}")
print(f"Dataset                    : {len(df)} existing trademarks")
print("Model                      : all-MiniLM-L6-v2")
print("Comparison                 : Query vs. Existing Trademarks")

print("\nTop 10 Most Semantically Similar Trademarks:")
print("-" * 65)

for rank, (_, row) in enumerate(results.head(10).iterrows(), start=1):
    print(
        f"{rank:2}. "
        f"{row.get('mark_id_char', 'N/A'):<25} "
        f"Class: {row.get('nice_class_processed', 'N/A'):<8} "
        f"Similarity: {row['semantic_similarity']:.4f}"
    )

print("-" * 65)
print("Higher score = greater semantic similarity.")
print("Note: Similarity score is an NLP measure, not a legal")
print("determination of trademark conflict or infringement.")
print("=" * 65)