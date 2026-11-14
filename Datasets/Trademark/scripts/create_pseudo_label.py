from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import os
import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from sentence_transformers import SentenceTransformer

from difflib import SequenceMatcher


# ============================================================
# PATHS
# ============================================================

INPUT_FILE = TRADEMARK_DIR / "Processed" / "trademark_preprocessed_2000.csv"

OUTPUT_FILE = TRADEMARK_DIR / "Processed" / "trademark_pseudo_training_500.csv"


# ============================================================
# 20 FIXED QUERY CASES
# ============================================================

QUERIES = [
    {
        "query": "machine pistol",
        "description": "pistols",
        "class": "009"
    },
    {
        "query": "smart health",
        "description": "medical health care services",
        "class": "044"
    },
    {
        "query": "green energy",
        "description": "energy generation and renewable energy services",
        "class": "040"
    },
    {
        "query": "digital payment",
        "description": "electronic payment and financial transaction services",
        "class": "036"
    },
    {
        "query": "cloud security",
        "description": "computer security and cloud computing security services",
        "class": "042"
    },
    {
        "query": "online education",
        "description": "education and online training services",
        "class": "041"
    },
    {
        "query": "smart home",
        "description": "smart home automation and electronic devices",
        "class": "009"
    },
    {
        "query": "medical device",
        "description": "medical devices and apparatus",
        "class": "010"
    },
    {
        "query": "fitness tracker",
        "description": "fitness tracking devices",
        "class": "009"
    },
    {
        "query": "electric vehicle",
        "description": "electric vehicles and parts",
        "class": "012"
    },
    {
        "query": "organic food",
        "description": "organic food products",
        "class": "029"
    },
    {
        "query": "financial services",
        "description": "financial and banking services",
        "class": "036"
    },
    {
        "query": "software platform",
        "description": "software as a service and computer software",
        "class": "042"
    },
    {
        "query": "mobile communication",
        "description": "mobile communication and telecommunications services",
        "class": "038"
    },
    {
        "query": "health insurance",
        "description": "health insurance services",
        "class": "036"
    },
    {
        "query": "fashion clothing",
        "description": "clothing and fashion garments",
        "class": "025"
    },
    {
        "query": "coffee products",
        "description": "coffee and coffee based beverages",
        "class": "030"
    },
    {
        "query": "beauty care",
        "description": "beauty care and cosmetic products",
        "class": "003"
    },
    {
        "query": "industrial machinery",
        "description": "industrial machinery and machines",
        "class": "007"
    },
    {
        "query": "digital entertainment",
        "description": "digital entertainment services",
        "class": "041"
    }
]


# ============================================================
# TEXT FUNCTIONS
# ============================================================

def normalize_text(text):
    if pd.isna(text):
        return ""

    text = str(text).lower()

    # Keep letters and numbers
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Normalize spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def compact_text(text):
    """
    Removes spaces so that:
    machine pistol
    machine-pistol
    machinepistol

    can still get similar character-level representations.
    """
    text = normalize_text(text)
    return text.replace(" ", "")


def normalize_class(value):
    if pd.isna(value):
        return ""

    value = str(value)

    numbers = re.findall(r"\d+", value)

    if not numbers:
        return ""

    return numbers[0].zfill(3)


# ============================================================
# FUZZY SIMILARITY
# ============================================================

def fuzzy_similarity(a, b):
    a = normalize_text(a)
    b = normalize_text(b)

    if not a or not b:
        return 0.0

    return SequenceMatcher(None, a, b).ratio()


# ============================================================
# PHONETIC-LIKE SIMILARITY
# ============================================================

def phonetic_code(text):

    text = normalize_text(text)

    if not text:
        return ""

    # Remove vowels
    text = re.sub(r"[aeiou]", "", text)

    # Collapse repeated characters
    text = re.sub(r"(.)\1+", r"\1", text)

    return text


def phonetic_similarity(a, b):

    a_code = phonetic_code(a)
    b_code = phonetic_code(b)

    if not a_code or not b_code:
        return 0.0

    return SequenceMatcher(None, a_code, b_code).ratio()


# ============================================================
# LOAD DATASET
# ============================================================

print("\n==============================================")
print("LOADING TRADEMARK DATASET")
print("==============================================")

df = pd.read_csv(INPUT_FILE, dtype=str)

df = df.fillna("")


print("Dataset size:", len(df))


# ============================================================
# REQUIRED COLUMNS
# ============================================================

required_columns = [
    "serial_no",
    "name_processed",
    "goods_services_processed",
    "nice_class_processed"
]

for col in required_columns:

    if col not in df.columns:

        raise ValueError(
            f"Required column missing: {col}"
        )


# ============================================================
# NORMALIZE DATASET TEXT
# ============================================================

df["name_text"] = (
    df["name_processed"]
    .fillna("")
    .apply(normalize_text)
)

df["name_compact"] = (
    df["name_processed"]
    .fillna("")
    .apply(compact_text)
)

df["service_text"] = (
    df["goods_services_processed"]
    .fillna("")
    .apply(normalize_text)
)

df["service_compact"] = (
    df["goods_services_processed"]
    .fillna("")
    .apply(compact_text)
)

df["class_normalized"] = (
    df["nice_class_processed"]
    .fillna("")
    .apply(normalize_class)
)


# ============================================================
# TF-IDF VECTORIZERS
# ============================================================

print("\n==============================================")
print("BUILDING TF-IDF MATRICES")
print("==============================================")


# -------------------------
# NAME WORD TF-IDF
# -------------------------

name_word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=1
)

name_word_matrix = name_word_vectorizer.fit_transform(
    df["name_text"]
)


# -------------------------
# NAME CHARACTER TF-IDF
# -------------------------

name_char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=1
)

name_char_matrix = name_char_vectorizer.fit_transform(
    df["name_compact"]
)


# -------------------------
# SERVICE WORD TF-IDF
# -------------------------

service_word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=1
)

service_word_matrix = service_word_vectorizer.fit_transform(
    df["service_text"]
)


# -------------------------
# SERVICE CHARACTER TF-IDF
# -------------------------

service_char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=1
)

service_char_matrix = service_char_vectorizer.fit_transform(
    df["service_compact"]
)


print("TF-IDF matrices ready.")


# ============================================================
# SEMANTIC MODEL
# ============================================================

print("\n==============================================")
print("LOADING SEMANTIC MODEL")
print("==============================================")

model = SentenceTransformer("all-MiniLM-L6-v2")


# ============================================================
# PRE-COMPUTE SEMANTIC EMBEDDINGS
# ============================================================

print("\nGenerating trademark name embeddings...")

name_embeddings = model.encode(
    df["name_text"].tolist(),
    show_progress_bar=True,
    normalize_embeddings=True
)


print("\nGenerating trademark service embeddings...")

service_embeddings = model.encode(
    df["service_text"].tolist(),
    show_progress_bar=True,
    normalize_embeddings=True
)


print("\nSemantic embeddings ready.")


# ============================================================
# STORE ALL RESULTS
# ============================================================

all_pseudo_records = []


# ============================================================
# PROCESS EACH QUERY
# ============================================================

for query_number, query_info in enumerate(QUERIES, start=1):

    query_name = query_info["query"]
    query_description = query_info["description"]
    query_class = normalize_class(query_info["class"])


    print("\n")
    print("====================================================")
    print(f"QUERY {query_number}/20")
    print("====================================================")

    print("Query:", query_name)
    print("Description:", query_description)
    print("Proposed class:", query_class)


    # ========================================================
    # QUERY TF-IDF
    # ========================================================

    query_name_text = normalize_text(query_name)
    query_name_compact = compact_text(query_name)

    query_service_text = normalize_text(query_description)
    query_service_compact = compact_text(query_description)


    # -------------------------
    # NAME WORD
    # -------------------------

    query_name_word = name_word_vectorizer.transform(
        [query_name_text]
    )

    name_word_similarity = cosine_similarity(
        query_name_word,
        name_word_matrix
    )[0]


    # -------------------------
    # NAME CHARACTER
    # -------------------------

    query_name_char = name_char_vectorizer.transform(
        [query_name_compact]
    )

    name_char_similarity = cosine_similarity(
        query_name_char,
        name_char_matrix
    )[0]


    # -------------------------
    # FINAL NAME TF-IDF
    # -------------------------

    name_tfidf_similarity = (
        0.50 * name_word_similarity
        +
        0.50 * name_char_similarity
    )


    # ========================================================
    # SERVICE TF-IDF
    # ========================================================

    query_service_word = service_word_vectorizer.transform(
        [query_service_text]
    )

    service_word_similarity = cosine_similarity(
        query_service_word,
        service_word_matrix
    )[0]


    query_service_char = service_char_vectorizer.transform(
        [query_service_compact]
    )

    service_char_similarity = cosine_similarity(
        query_service_char,
        service_char_matrix
    )[0]


    service_tfidf_similarity = (
        0.50 * service_word_similarity
        +
        0.50 * service_char_similarity
    )


    # ========================================================
    # SEMANTIC SIMILARITY
    # ========================================================

    query_name_embedding = model.encode(
        [query_name_text],
        normalize_embeddings=True
    )

    query_service_embedding = model.encode(
        [query_service_text],
        normalize_embeddings=True
    )


    name_semantic_similarity = (
        np.dot(
            name_embeddings,
            query_name_embedding[0]
        )
    )

    service_semantic_similarity = (
        np.dot(
            service_embeddings,
            query_service_embedding[0]
        )
    )


    # ========================================================
    # FUZZY + PHONETIC
    # ========================================================

    name_fuzzy_similarity = np.array([
        fuzzy_similarity(
            query_name_text,
            value
        )
        for value in df["name_text"]
    ])


    name_phonetic_similarity = np.array([
        phonetic_similarity(
            query_name_text,
            value
        )
        for value in df["name_text"]
    ])


    # ========================================================
    # NAME SIMILARITY
    # ========================================================

    name_similarity = (
        0.35 * name_tfidf_similarity
        +
        0.35 * name_semantic_similarity
        +
        0.20 * name_fuzzy_similarity
        +
        0.10 * name_phonetic_similarity
    )


    # ========================================================
    # SERVICE SIMILARITY
    # ========================================================

    service_similarity = (
        0.50 * service_tfidf_similarity
        +
        0.50 * service_semantic_similarity
    )


    # ========================================================
    # SIMILARITY DIFFERENCE
    # ========================================================

    similarity_difference = (
        name_semantic_similarity
        -
        name_tfidf_similarity
    )


    # ========================================================
    # NICE CLASS MATCH
    # ========================================================

    class_match = (
        df["class_normalized"]
        .values
        ==
        query_class
    ).astype(int)


    # ========================================================
    # FINAL COMBINED SCORE
    # ========================================================

    combined_score = (
        0.50 * name_similarity
        +
        0.35 * service_similarity
        +
        0.15 * class_match
    )


    # ========================================================
    # BUILD COMPLETE RESULT DATAFRAME
    # ========================================================

    results = pd.DataFrame({

        "query": query_name,

        "query_description": query_description,

        "proposed_class": query_class,

        "serial_no": df["serial_no"].values,

        "trademark_name": df["name_processed"].values,

        "goods_services": df[
            "goods_services_processed"
        ].values,

        "nice_class": df[
            "nice_class_processed"
        ].values,

        "owner": df["owner"].values
        if "owner" in df.columns
        else "",

        "name_tfidf_similarity":
            name_tfidf_similarity,

        "name_semantic_similarity":
            name_semantic_similarity,

        "name_fuzzy_similarity":
            name_fuzzy_similarity,

        "name_phonetic_similarity":
            name_phonetic_similarity,

        "service_tfidf_similarity":
            service_tfidf_similarity,

        "service_semantic_similarity":
            service_semantic_similarity,

        "name_similarity":
            name_similarity,

        "service_similarity":
            service_similarity,

        "similarity_difference":
            similarity_difference,

        "class_match":
            class_match,

        "combined_score":
            combined_score
    })


    # ========================================================
    # SORT BY COMBINED SCORE
    # ========================================================

    results = results.sort_values(
        by="combined_score",
        ascending=False
    ).reset_index(drop=True)


    # ========================================================
    # SAME CLASS CANDIDATES
    # ========================================================

    same_class = results[
        results["class_match"] == 1
    ].copy()


    same_class = same_class.head(10)


    # ========================================================
    # DIFFERENT CLASS CANDIDATES
    # ========================================================

    different_class = results[
        results["class_match"] == 0
    ].copy()


    # ========================================================
    # STRONG DIFFERENT-CLASS
    # ========================================================

    strong_different = (
        different_class
        .sort_values(
            by="combined_score",
            ascending=False
        )
        .head(10)
    )


    # ========================================================
    # LOW-SIMILARITY DIFFERENT-CLASS
    # ========================================================

    low_similarity = (
        different_class
        .sort_values(
            by="combined_score",
            ascending=True
        )
        .head(5)
    )


    # ========================================================
    # COMBINE 25 CANDIDATES
    # ========================================================

    selected = pd.concat([
        same_class,
        strong_different,
        low_similarity
    ])


    # Remove duplicate trademarks
    selected = selected.drop_duplicates(
        subset=["serial_no"]
    )


    # ========================================================
    # FILL IF FEWER THAN 25
    # ========================================================

    if len(selected) < 25:

        remaining = results[
            ~results["serial_no"].isin(
                selected["serial_no"]
            )
        ]

        needed = 25 - len(selected)

        selected = pd.concat([
            selected,
            remaining.head(needed)
        ])


    # ========================================================
    # FINAL 25 RANKING
    # ========================================================

    selected = (
        selected
        .sort_values(
            by="combined_score",
            ascending=False
        )
        .head(25)
        .reset_index(drop=True)
    )


    # ========================================================
    # PSEUDO LABELS
    # ========================================================

    labels = []

    for rank in range(1, len(selected) + 1):

        if rank <= 9:
            label = "High"

        elif rank <= 17:
            label = "Medium"

        else:
            label = "Low"

        labels.append(label)


    selected["rank"] = range(
        1,
        len(selected) + 1
    )

    selected["risk_label"] = labels


    # ========================================================
    # ADD QUERY NUMBER
    # ========================================================

    selected["query_number"] = query_number


    # ========================================================
    # APPEND
    # ========================================================

    all_pseudo_records.append(
        selected
    )


    # ========================================================
    # DISPLAY SUMMARY
    # ========================================================

    print("\nSelected candidates:", len(selected))

    print(
        selected["risk_label"]
        .value_counts()
        .to_dict()
    )


# ============================================================
# COMBINE ALL 20 QUERIES
# ============================================================

print("\n")
print("====================================================")
print("COMBINING ALL PSEUDO-LABELED DATA")
print("====================================================")


final_df = pd.concat(
    all_pseudo_records,
    ignore_index=True
)


# ============================================================
# SAVE
# ============================================================

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)


final_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("====================================================")
print("PSEUDO-LABELING COMPLETED")
print("====================================================")

print(
    "Total records:",
    len(final_df)
)

print(
    "\nRisk distribution:"
)

print(
    final_df["risk_label"]
    .value_counts()
)


print(
    "\nQueries:",
    final_df["query_number"].nunique()
)


print(
    "\nOutput file:"
)

print(
    OUTPUT_FILE
)


print("\nFirst 10 records:")

print(
    final_df[
        [
            "query",
            "trademark_name",
            "nice_class",
            "name_similarity",
            "service_similarity",
            "class_match",
            "combined_score",
            "risk_label"
        ]
    ].head(10)
)


print("\n====================================================")
print("DONE")
print("====================================================")