from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import pandas as pd
import re
from difflib import SequenceMatcher

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. LOAD TRADEMARK DATASET
# ============================================================

file = TRADEMARK_DIR / "Processed" / "trademark_preprocessed_2000.csv"

df = pd.read_csv(
    file,
    dtype=str,
    low_memory=False
)

# Required columns
df["name_processed"] = (
    df["name_processed"]
    .fillna("")
    .astype(str)
)

df["goods_services_processed"] = (
    df["goods_services_processed"]
    .fillna("")
    .astype(str)
)

df["nice_class_processed"] = (
    df["nice_class_processed"]
    .fillna("")
    .astype(str)
)


# ============================================================
# 2. TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9]+",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def compact_text(text):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(text).lower()
    )


# ============================================================
# 3. PHONETIC REPRESENTATION
# ============================================================

def phonetic_code(text):

    text = compact_text(text)

    if not text:
        return ""

    # Remove vowels
    code = re.sub(
        r"[aeiou]",
        "",
        text
    )

    # Remove repeated consecutive characters
    code = re.sub(
        r"(.)\1+",
        r"\1",
        code
    )

    return code


# ============================================================
# 4. GET USER INPUT
# ============================================================

query = input(
    "\nEnter proposed trademark: "
).strip()

query_description = input(
    "Enter goods/services description: "
).strip()

query_class = input(
    "Enter Nice Class (optional, e.g. 09): "
).strip()


query_word = normalize_text(query)
query_char = compact_text(query)

query_description_word = normalize_text(
    query_description
)

query_description_char = compact_text(
    query_description
)


# ============================================================
# 5. PREPARE NAME TEXT
# ============================================================

name_word_text = df["name_processed"].apply(
    normalize_text
)

name_char_text = name_word_text.apply(
    compact_text
)


# ============================================================
# 6. PREPARE GOODS/SERVICES TEXT
# ============================================================

service_word_text = df[
    "goods_services_processed"
].apply(
    normalize_text
)

service_char_text = service_word_text.apply(
    compact_text
)


# ============================================================
# 7. NAME TF-IDF - WORD
# ============================================================

print("\nBuilding trademark name TF-IDF...")

name_word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=1
)

name_word_matrix = name_word_vectorizer.fit_transform(
    name_word_text
)

name_word_query = name_word_vectorizer.transform(
    [query_word]
)

name_word_scores = cosine_similarity(
    name_word_query,
    name_word_matrix
).flatten()


# ============================================================
# 8. NAME TF-IDF - CHARACTER
# ============================================================

print("Building trademark character TF-IDF...")

name_char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=1
)

name_char_matrix = name_char_vectorizer.fit_transform(
    name_char_text
)

name_char_query = name_char_vectorizer.transform(
    [query_char]
)

name_char_scores = cosine_similarity(
    name_char_query,
    name_char_matrix
).flatten()


# ============================================================
# 9. FINAL NAME TF-IDF
# ============================================================

name_tfidf_scores = (
    0.50 * name_word_scores
    +
    0.50 * name_char_scores
)


# ============================================================
# 10. GOODS/SERVICES TF-IDF - WORD
# ============================================================

print("Building goods/services TF-IDF...")

service_word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=1
)

service_word_matrix = (
    service_word_vectorizer.fit_transform(
        service_word_text
    )
)

service_word_query = (
    service_word_vectorizer.transform(
        [query_description_word]
    )
)

service_word_scores = cosine_similarity(
    service_word_query,
    service_word_matrix
).flatten()


# ============================================================
# 11. GOODS/SERVICES TF-IDF - CHARACTER
# ============================================================

service_char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=1
)

service_char_matrix = (
    service_char_vectorizer.fit_transform(
        service_char_text
    )
)

service_char_query = (
    service_char_vectorizer.transform(
        [query_description_char]
    )
)

service_char_scores = cosine_similarity(
    service_char_query,
    service_char_matrix
).flatten()


# ============================================================
# 12. FINAL SERVICE TF-IDF
# ============================================================

service_tfidf_scores = (
    0.50 * service_word_scores
    +
    0.50 * service_char_scores
)


# ============================================================
# 13. SEMANTIC MODEL
# ============================================================

print("\nLoading semantic model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ============================================================
# 14. NAME SEMANTIC SIMILARITY
# ============================================================

print("Generating trademark name embeddings...")

name_embeddings = model.encode(
    name_word_text.tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

query_name_embedding = model.encode(
    [query_word],
    normalize_embeddings=True
)

name_semantic_scores = cosine_similarity(
    query_name_embedding,
    name_embeddings
).flatten()


# ============================================================
# 15. GOODS/SERVICES SEMANTIC SIMILARITY
# ============================================================

print("Generating goods/services embeddings...")

service_embeddings = model.encode(
    service_word_text.tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

query_service_embedding = model.encode(
    [query_description_word],
    normalize_embeddings=True
)

service_semantic_scores = cosine_similarity(
    query_service_embedding,
    service_embeddings
).flatten()


# ============================================================
# 16. FUZZY NAME SIMILARITY
# ============================================================

print("Calculating fuzzy name similarity...")

query_compact = compact_text(query)

fuzzy_scores = []

for name in name_char_text:

    score = SequenceMatcher(
        None,
        query_compact,
        name
    ).ratio()

    fuzzy_scores.append(score)

fuzzy_scores = pd.Series(
    fuzzy_scores
).values


# ============================================================
# 17. PHONETIC NAME SIMILARITY
# ============================================================

print("Calculating phonetic similarity...")

query_phonetic = phonetic_code(
    query
)

phonetic_scores = []

for name in name_char_text:

    candidate_phonetic = phonetic_code(
        name
    )

    if not query_phonetic or not candidate_phonetic:

        score = 0.0

    else:

        score = SequenceMatcher(
            None,
            query_phonetic,
            candidate_phonetic
        ).ratio()

    phonetic_scores.append(score)

phonetic_scores = pd.Series(
    phonetic_scores
).values


# ============================================================
# 18. CREATE FEATURE DATAFRAME
# ============================================================

results = df.copy()


# ------------------------------------------------------------
# NAME FEATURES
# ------------------------------------------------------------

results["name_tfidf_similarity"] = (
    name_tfidf_scores
)

results["name_semantic_similarity"] = (
    name_semantic_scores
)

results["name_fuzzy_similarity"] = (
    fuzzy_scores
)

results["name_phonetic_similarity"] = (
    phonetic_scores
)


# ------------------------------------------------------------
# SERVICE FEATURES
# ------------------------------------------------------------

results["service_tfidf_similarity"] = (
    service_tfidf_scores
)

results["service_semantic_similarity"] = (
    service_semantic_scores
)


# ============================================================
# 19. NAME SIMILARITY
# ============================================================

results["name_similarity"] = (
    0.35 * results["name_tfidf_similarity"]
    +
    0.35 * results["name_semantic_similarity"]
    +
    0.20 * results["name_fuzzy_similarity"]
    +
    0.10 * results["name_phonetic_similarity"]
)


# ============================================================
# 20. SERVICE SIMILARITY
# ============================================================

results["service_similarity"] = (
    0.50 * results["service_tfidf_similarity"]
    +
    0.50 * results["service_semantic_similarity"]
)


# ============================================================
# 21. SIMILARITY DIFFERENCE
# ============================================================

results["similarity_difference"] = (
    results["name_semantic_similarity"]
    -
    results["name_tfidf_similarity"]
)


# ============================================================
# 22. NICE CLASS MATCH
# ============================================================

if query_class:

    query_class = (
        query_class
        .replace("Class", "")
        .strip()
    )

    query_numbers = re.findall(
        r"\d+",
        query_class
    )

    if query_numbers:

        query_class = query_numbers[0].zfill(3)

    else:

        query_class = ""

    def check_class(value):

        existing_numbers = re.findall(
            r"\d+",
            str(value)
        )

        existing_classes = [
            number.zfill(3)
            for number in existing_numbers
        ]

        return int(
            query_class in existing_classes
        )

    results["class_match"] = (
        results["nice_class_processed"]
        .apply(check_class)
    )

else:

    results["class_match"] = 0


# ============================================================
# 23. FINAL COMBINED SCORE
# ============================================================

results["combined_score"] = (
    0.50 * results["name_similarity"]
    +
    0.35 * results["service_similarity"]
    +
    0.15 * results["class_match"]
)


# ============================================================
# 24. SORT RESULTS
# ============================================================

results = results.sort_values(
    by="combined_score",
    ascending=False
).reset_index(drop=True)


# ============================================================
# 25. DISPLAY TOP 10
# ============================================================

print("\n==========================================")
print("TOP TRADEMARK FEATURE RESULTS")
print("==========================================\n")

print(
    "Proposed Trademark :",
    query
)

print(
    "Description        :",
    query_description
)

print(
    "Nice Class         :",
    query_class if query_class else "Not specified"
)

print(
    "Compared Against   :",
    len(df),
    "existing trademarks"
)

print()


for rank, (_, row) in enumerate(
    results.head(10).iterrows(),
    start=1
):

    print(
        f"{rank}. "
        f"{row['mark_id_char']} | "
        f"Class: {row['nice_class_processed']} | "
        f"Name TF-IDF: "
        f"{row['name_tfidf_similarity']:.4f} | "
        f"Name Semantic: "
        f"{row['name_semantic_similarity']:.4f} | "
        f"Fuzzy: "
        f"{row['name_fuzzy_similarity']:.4f} | "
        f"Phonetic: "
        f"{row['name_phonetic_similarity']:.4f} | "
        f"Service: "
        f"{row['service_similarity']:.4f} | "
        f"Class: "
        f"{row['class_match']} | "
        f"Combined: "
        f"{row['combined_score']:.4f}"
    )


# ============================================================
# 26. SAVE FEATURE DATASET
# ============================================================

output_file = (
    TRADEMARK_DIR / "Processed" / "trademark_feature_results.csv"
)

results.to_csv(
    output_file,
    index=False
)


print("\n==========================================")
print("FEATURE DATASET SAVED")
print("==========================================")

print(output_file)