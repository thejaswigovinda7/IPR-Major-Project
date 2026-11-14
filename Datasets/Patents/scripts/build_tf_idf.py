import json
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer


# Project paths
PATENTS_DIR = Path(__file__).resolve().parents[1]

DATASET_FILE = PATENTS_DIR / "processed" / "patents_cleaned_2000.json"
MODEL_DIR = PATENTS_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load the cleaned patent dataset
print("Loading patent dataset...")

with open(DATASET_FILE, "r", encoding="utf-8") as f:
    patents = json.load(f)

print(f"Loaded {len(patents)} patent records.")


# 2. Extract the text used for similarity
texts = []

for patent in patents:
    text = patent.get("cleaned_combined_text", "")

    if text and text.strip():
        texts.append(text)


print(f"Valid text records: {len(texts)}")


# 3. Create TF-IDF vectorizer
print("Building TF-IDF model...")

vectorizer = TfidfVectorizer(
    max_features=25000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.85,
    sublinear_tf=True
)


# 4. Convert patent text into TF-IDF vectors
tfidf_matrix = vectorizer.fit_transform(texts)

print(f"TF-IDF matrix shape: {tfidf_matrix.shape}")


# 5. Save the model and vectors
model_file = MODEL_DIR / "patent_tfidf.pkl"

with open(model_file, "wb") as f:
    pickle.dump(
        {
            "vectorizer": vectorizer,
            "tfidf_matrix": tfidf_matrix,
            "patents": patents
        },
        f
    )


print("\nTF-IDF model created successfully!")
print(f"Saved to: {model_file}")