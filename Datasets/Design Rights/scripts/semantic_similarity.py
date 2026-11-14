from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
DESIGN_DIR = DATASETS_DIR / "Design Rights"
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Dataset
file = DESIGN_DIR / "Processed" / "design_final_2000.csv"

df = pd.read_csv(file, dtype=str, low_memory=False)
df["nlp_text"] = df["nlp_text"].fillna("")

# Load semantic model
model = SentenceTransformer("all-MiniLM-L6-v2")

print("Generating semantic embeddings...")

# Generate embeddings
embeddings = model.encode(
    df["nlp_text"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

# Test query
query = "cutting chart"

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

# Top results
results = df.sort_values(
    by="semantic_similarity",
    ascending=False
)

print("\nTop 10 Semantic Similarity Results:\n")

for i, row in results.head(10).iterrows():
    print(
        f"{row.get('design_title', 'N/A')} | "
        f"Class {row.get('classification_number', 'N/A')} | "
        f"Similarity: {row['semantic_similarity']:.4f}"
    )