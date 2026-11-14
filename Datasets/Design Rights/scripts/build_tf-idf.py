from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
DESIGN_DIR = DATASETS_DIR / "Design Rights"
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load final dataset
file = DESIGN_DIR / "Processed" / "design_final_2000.csv"

df = pd.read_csv(
    file,
    dtype=str,
    low_memory=False
)

# Make sure NLP text has no missing values
df["nlp_text"] = df["nlp_text"].fillna("")

# --------------------------------------------------
# TF-IDF
# --------------------------------------------------

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2
)

tfidf_matrix = vectorizer.fit_transform(
    df["nlp_text"]
)

print("TF-IDF matrix shape:", tfidf_matrix.shape)

# --------------------------------------------------
# Query
# --------------------------------------------------

query = "cutting chart"

query_vector = vectorizer.transform([query])

# --------------------------------------------------
# Cosine similarity
# --------------------------------------------------

similarities = cosine_similarity(
    query_vector,
    tfidf_matrix
).flatten()

# Add similarity scores
df["similarity"] = similarities

# Sort highest similarity first
results = df.sort_values(
    by="similarity",
    ascending=False
)

# --------------------------------------------------
# Display Top 10
# --------------------------------------------------

print("\nQuery:", query)
print("\nTop 10 similar designs:\n")

for i, (_, row) in enumerate(
    results.head(10).iterrows(),
    start=1
):
    print(
        f"{i}. "
        f"{row['design_title']} | "
        f"Class: {row['classification_number']} | "
        f"Similarity: {row['similarity']:.4f}"
    )