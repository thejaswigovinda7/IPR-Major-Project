from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import re
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import SequenceMatcher


# ============================================================
# FILE PATH
# ============================================================

DATA_FILE = TRADEMARK_DIR / "Processed" / "trademark_preprocessed_2000.csv"


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading trademark dataset...")

df = pd.read_csv(
    DATA_FILE,
    dtype=str,
    low_memory=False
)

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

print(f"Existing trademarks loaded: {len(df)}")


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# NICE CLASS
# ============================================================

def normalize_classes(value):

    numbers = re.findall(
        r"\d+",
        str(value)
    )

    classes = []

    for number in numbers:

        number = int(number)

        if 1 <= number <= 45:

            classes.append(
                str(number).zfill(3)
            )

    return classes


def class_match(
    query_class,
    existing_class
):

    query_classes = set(
        normalize_classes(query_class)
    )

    existing_classes = set(
        normalize_classes(existing_class)
    )

    if not query_classes or not existing_classes:

        return 0

    return int(
        bool(
            query_classes.intersection(
                existing_classes
            )
        )
    )


# ============================================================
# FUZZY NAME SIMILARITY
# ============================================================

def fuzzy_similarity(
    query,
    existing
):

    query = clean_text(query)
    existing = clean_text(existing)

    if not query or not existing:

        return 0.0

    return SequenceMatcher(
        None,
        query,
        existing
    ).ratio()


# ============================================================
# PHONETIC REPRESENTATION
# ============================================================

def phonetic_code(text):

    """
    Simple consonant-based phonetic representation.

    This is a lightweight prototype feature,
    not a legal phonetic-search engine.
    """

    text = clean_text(text)

    if not text:

        return ""

    words = text.split()

    codes = []

    for word in words:

        word = re.sub(
            r"[aeiou]",
            "",
            word
        )

        word = re.sub(
            r"(.)\1+",
            r"\1",
            word
        )

        codes.append(word)

    return " ".join(codes)


def phonetic_similarity(
    query,
    existing
):

    query_code = phonetic_code(query)

    existing_code = phonetic_code(existing)

    if not query_code or not existing_code:

        return 0.0

    return SequenceMatcher(
        None,
        query_code,
        existing_code
    ).ratio()


# ============================================================
# SEMANTIC MODEL
# ============================================================

print("Loading semantic model...")

semantic_model = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)


# ============================================================
# NAME TF-IDF
# ============================================================

print("Building name word TF-IDF model...")

name_word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=1
)

name_word_matrix = (
    name_word_vectorizer.fit_transform(
        df["name_processed"]
    )
)


print("Building name character TF-IDF model...")

name_char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=1
)

name_char_matrix = (
    name_char_vectorizer.fit_transform(
        df["name_processed"]
    )
)


# ============================================================
# GOODS / SERVICES TF-IDF
# ============================================================

print("Building goods/services word TF-IDF model...")

service_word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=1
)

service_word_matrix = (
    service_word_vectorizer.fit_transform(
        df["goods_services_processed"]
    )
)


print("Building goods/services character TF-IDF model...")

service_char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=1
)

service_char_matrix = (
    service_char_vectorizer.fit_transform(
        df["goods_services_processed"]
    )
)


# ============================================================
# SEMANTIC EMBEDDINGS
# ============================================================

print("Generating trademark name embeddings...")

name_embeddings = semantic_model.encode(
    df["name_processed"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)


print("Generating goods/services embeddings...")

service_embeddings = semantic_model.encode(
    df["goods_services_processed"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)


print("\nAnalyzer initialization complete.")


# ============================================================
# MAIN ANALYZER
# ============================================================

def analyze_trademark(
    trademark_name,
    description,
    nice_class
):

    trademark_name = clean_text(
        trademark_name
    )

    description = clean_text(
        description
    )

    nice_class = str(
        nice_class
    ).strip()


    if not trademark_name:

        raise ValueError(
            "Trademark name cannot be empty."
        )

    if not description:

        raise ValueError(
            "Goods/services description cannot be empty."
        )

    if not nice_class:

        raise ValueError(
            "Nice Class cannot be empty."
        )


    # ========================================================
    # 1. NAME TF-IDF
    # ========================================================

    name_word_query = (
        name_word_vectorizer.transform(
            [trademark_name]
        )
    )

    name_word_scores = cosine_similarity(
        name_word_query,
        name_word_matrix
    ).flatten()


    name_char_query = (
        name_char_vectorizer.transform(
            [trademark_name]
        )
    )

    name_char_scores = cosine_similarity(
        name_char_query,
        name_char_matrix
    ).flatten()


    name_tfidf = (
        0.50 * name_word_scores
        +
        0.50 * name_char_scores
    )


    # ========================================================
    # 2. NAME SEMANTIC SIMILARITY
    # ========================================================

    name_query_embedding = (
        semantic_model.encode(
            [trademark_name],
            normalize_embeddings=True
        )
    )

    name_semantic = cosine_similarity(
        name_query_embedding,
        name_embeddings
    ).flatten()


    # ========================================================
    # 3. FUZZY + PHONETIC
    # ========================================================

    fuzzy_scores = []

    phonetic_scores = []


    for existing_name in df[
        "name_processed"
    ]:

        fuzzy_scores.append(
            fuzzy_similarity(
                trademark_name,
                existing_name
            )
        )

        phonetic_scores.append(
            phonetic_similarity(
                trademark_name,
                existing_name
            )
        )


    fuzzy_scores = pd.Series(
        fuzzy_scores
    ).values

    phonetic_scores = pd.Series(
        phonetic_scores
    ).values


    # ========================================================
    # 4. NAME COMBINED FEATURE
    # ========================================================

    name_similarity = (

        0.35 * name_tfidf

        +

        0.35 * name_semantic

        +

        0.20 * fuzzy_scores

        +

        0.10 * phonetic_scores
    )


    # ========================================================
    # 5. GOODS / SERVICES TF-IDF
    # ========================================================

    service_word_query = (
        service_word_vectorizer.transform(
            [description]
        )
    )

    service_word_scores = cosine_similarity(
        service_word_query,
        service_word_matrix
    ).flatten()


    service_char_query = (
        service_char_vectorizer.transform(
            [description]
        )
    )

    service_char_scores = cosine_similarity(
        service_char_query,
        service_char_matrix
    ).flatten()


    service_tfidf = (

        0.50 * service_word_scores

        +

        0.50 * service_char_scores
    )


    # ========================================================
    # 6. GOODS / SERVICES SEMANTIC
    # ========================================================

    service_query_embedding = (
        semantic_model.encode(
            [description],
            normalize_embeddings=True
        )
    )

    service_semantic = cosine_similarity(
        service_query_embedding,
        service_embeddings
    ).flatten()


    # ========================================================
    # 7. GOODS / SERVICES SIMILARITY
    # ========================================================

    service_similarity = (

        0.50 * service_tfidf

        +

        0.50 * service_semantic
    )


    # ========================================================
    # 8. NICE CLASS
    # ========================================================

    class_scores = (
        df["nice_class_processed"]
        .apply(
            lambda x:
            class_match(
                nice_class,
                x
            )
        )
        .values
    )


    # ========================================================
    # 9. OVERALL EVIDENCE SCORE
    # ========================================================

    final_score = (

        0.50 * name_similarity

        +

        0.35 * service_similarity

        +

        0.15 * class_scores
    )


    # ========================================================
    # BUILD RESULTS
    # ========================================================

    results = df.copy()


    results["name_tfidf"] = (
        name_tfidf
    )

    results["name_semantic"] = (
        name_semantic
    )

    results["fuzzy_similarity"] = (
        fuzzy_scores
    )

    results["phonetic_similarity"] = (
        phonetic_scores
    )

    results["name_similarity"] = (
        name_similarity
    )


    results["service_tfidf"] = (
        service_tfidf
    )

    results["service_semantic"] = (
        service_semantic
    )

    results["service_similarity"] = (
        service_similarity
    )


    results["class_match"] = (
        class_scores
    )


    results["final_score"] = (
        final_score
    )


    # ========================================================
    # RANK
    # ========================================================

    results = (
        results
        .sort_values(
            by="final_score",
            ascending=False
        )
        .reset_index(drop=True)
    )


    # ========================================================
    # RETURN TOP 20
    # ========================================================
    #
    # We use 20 instead of 10 so the agent has
    # a larger candidate pool.
    # ========================================================

    return results.head(20).copy()


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 70)
    print("TRADEMARK ANALYZER TEST")
    print("=" * 70)


    trademark = input(
        "\nEnter trademark name: "
    ).strip()


    description = input(
        "Enter goods/services description: "
    ).strip()


    nice_class = input(
        "Enter Nice Class: "
    ).strip()


    results = analyze_trademark(
        trademark,
        description,
        nice_class
    )


    print("\n" + "=" * 70)
    print("TOP 20 CANDIDATES")
    print("=" * 70)


    for index, row in results.iterrows():

        print(
            f"\n{index + 1}. "
            f"{row['name_processed']}"
        )

        print(
            f"   Nice Class          : "
            f"{row['nice_class_processed']}"
        )

        print(
            f"   Name TF-IDF         : "
            f"{row['name_tfidf']:.4f}"
        )

        print(
            f"   Name Semantic       : "
            f"{row['name_semantic']:.4f}"
        )

        print(
            f"   Fuzzy Similarity    : "
            f"{row['fuzzy_similarity']:.4f}"
        )

        print(
            f"   Phonetic Similarity : "
            f"{row['phonetic_similarity']:.4f}"
        )

        print(
            f"   Name Similarity     : "
            f"{row['name_similarity']:.4f}"
        )

        print(
            f"   Service TF-IDF      : "
            f"{row['service_tfidf']:.4f}"
        )

        print(
            f"   Service Semantic    : "
            f"{row['service_semantic']:.4f}"
        )

        print(
            f"   Service Similarity  : "
            f"{row['service_similarity']:.4f}"
        )

        print(
            f"   Class Match         : "
            f"{row['class_match']}"
        )

        print(
            f"   Final Score         : "
            f"{row['final_score']:.4f}"
        )


    print("\n" + "=" * 70)
    print("NOTE")
import re
import os
import pandas as pd
import numpy as np
import joblib

from sentence_transformers import SentenceTransformer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from difflib import SequenceMatcher


# ============================================================
# FILE PATHS
# ============================================================

DATA_FILE = TRADEMARK_DIR / "Processed" / "trademark_preprocessed_2000.csv"

MODEL_FILE = TRADEMARK_DIR / "Models" / "random_forest.pkl"


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading trademark dataset...")

df = pd.read_csv(
    DATA_FILE,
    dtype=str,
    low_memory=False
)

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

if "owner" in df.columns:
    df["owner"] = df["owner"].fillna("").astype(str)

print(f"Existing trademarks loaded: {len(df)}")


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def compact_text(text):

    text = clean_text(text)

    return text.replace(" ", "")


# ============================================================
# NICE CLASS
# ============================================================

def normalize_classes(value):

    numbers = re.findall(
        r"\d+",
        str(value)
    )

    classes = []

    for number in numbers:

        number = int(number)

        if 1 <= number <= 45:

            classes.append(
                str(number).zfill(3)
            )

    return classes


def class_match(
    query_class,
    existing_class
):

    query_classes = set(
        normalize_classes(query_class)
    )

    existing_classes = set(
        normalize_classes(existing_class)
    )

    if not query_classes or not existing_classes:
        return 0

    return int(
        bool(
            query_classes.intersection(
                existing_classes
            )
        )
    )


# ============================================================
# FUZZY SIMILARITY
# ============================================================

def fuzzy_similarity(
    query,
    existing
):

    query = clean_text(query)
    existing = clean_text(existing)

    if not query or not existing:
        return 0.0

    return SequenceMatcher(
        None,
        query,
        existing
    ).ratio()


# ============================================================
# PHONETIC REPRESENTATION
# ============================================================

def phonetic_code(text):

    text = clean_text(text)

    if not text:
        return ""

    words = text.split()

    codes = []

    for word in words:

        word = re.sub(
            r"[aeiou]",
            "",
            word
        )

        word = re.sub(
            r"(.)\1+",
            r"\1",
            word
        )

        codes.append(word)

    return " ".join(codes)


def phonetic_similarity(
    query,
    existing
):

    query_code = phonetic_code(query)

    existing_code = phonetic_code(existing)

    if not query_code or not existing_code:
        return 0.0

    return SequenceMatcher(
        None,
        query_code,
        existing_code
    ).ratio()


# ============================================================
# LOAD RANDOM FOREST
# ============================================================

print("Loading Random Forest model...")

if not os.path.exists(MODEL_FILE):

    raise FileNotFoundError(
        f"Random Forest model not found:\n{MODEL_FILE}"
    )

random_forest = joblib.load(
    MODEL_FILE
)

print("Random Forest loaded.")


# ============================================================
# SEMANTIC MODEL
# ============================================================

print("Loading semantic model...")

semantic_model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    local_files_only=True
)


# ============================================================
# PREPARE NORMALIZED DATA
# ============================================================

df["name_text"] = (  
    df["name_processed"]
    .apply(clean_text)
)

df["name_compact"] = (
    df["name_processed"]
    .apply(compact_text)
)

df["service_text"] = (
    df["goods_services_processed"]
    .apply(clean_text)
)

df["service_compact"] = (
    df["goods_services_processed"]
    .apply(compact_text)
)


# ============================================================
# NAME WORD TF-IDF
# ============================================================

print("Building name word TF-IDF model...")

name_word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=1
)

name_word_matrix = (
    name_word_vectorizer.fit_transform(
        df["name_text"]
    )
)


# ============================================================
# NAME CHARACTER TF-IDF
# ============================================================

print("Building name character TF-IDF model...")

name_char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=1
)

name_char_matrix = (
    name_char_vectorizer.fit_transform(
        df["name_compact"]
    )
)


# ============================================================
# SERVICE WORD TF-IDF
# ============================================================

print("Building service word TF-IDF model...")

service_word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=1
)

service_word_matrix = (
    service_word_vectorizer.fit_transform(
        df["service_text"]
    )
)


# ============================================================
# SERVICE CHARACTER TF-IDF
# ============================================================

print("Building service character TF-IDF model...")

service_char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=1
)

service_char_matrix = (
    service_char_vectorizer.fit_transform(
        df["service_compact"]
    )
)


# ============================================================
# SEMANTIC EMBEDDINGS
# ============================================================

print("Generating trademark name embeddings...")

name_embeddings = semantic_model.encode(
    df["name_text"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)


print("Generating goods/services embeddings...")

service_embeddings = semantic_model.encode(
    df["service_text"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)


print("\nAnalyzer initialization complete.")


# ============================================================
# MAIN ANALYZER
# ============================================================

def analyze_trademark(
    trademark_name,
    description,
    nice_class
):

    # ========================================================
    # CLEAN INPUT
    # ========================================================

    trademark_name = clean_text(
        trademark_name
    )

    description = clean_text(
        description
    )

    nice_class = str(
        nice_class
    ).strip()


    if not trademark_name:

        raise ValueError(
            "Trademark name cannot be empty."
        )

    if not description:

        raise ValueError(
            "Goods/services description cannot be empty."
        )

    if not nice_class:

        raise ValueError(
            "Nice Class cannot be empty."
        )


    # ========================================================
    # QUERY TEXT
    # ========================================================

    trademark_name_compact = compact_text(
        trademark_name
    )

    description_compact = compact_text(
        description
    )


    # ========================================================
    # 1. NAME TF-IDF
    # ========================================================

    name_word_query = (
        name_word_vectorizer.transform(
            [trademark_name]
        )
    )

    name_word_scores = cosine_similarity(
        name_word_query,
        name_word_matrix
    ).flatten()


    name_char_query = (
        name_char_vectorizer.transform(
            [trademark_name_compact]
        )
    )

    name_char_scores = cosine_similarity(
        name_char_query,
        name_char_matrix
    ).flatten()


    name_tfidf = (
        0.50 * name_word_scores
        +
        0.50 * name_char_scores
    )


    # ========================================================
    # 2. NAME SEMANTIC SIMILARITY
    # ========================================================

    name_query_embedding = (
        semantic_model.encode(
            [trademark_name],
            normalize_embeddings=True
        )
    )

    name_semantic = cosine_similarity(
        name_query_embedding,
        name_embeddings
    ).flatten()


    # ========================================================
    # 3. FUZZY + PHONETIC
    # ========================================================

    fuzzy_scores = []

    phonetic_scores = []


    for existing_name in df["name_text"]:

        fuzzy_scores.append(
            fuzzy_similarity(
                trademark_name,
                existing_name
            )
        )

        phonetic_scores.append(
            phonetic_similarity(
                trademark_name,
                existing_name
            )
        )


    fuzzy_scores = np.array(
        fuzzy_scores
    )

    phonetic_scores = np.array(
        phonetic_scores
    )


    # ========================================================
    # 4. NAME SIMILARITY
    # ========================================================

    name_similarity = (

        0.35 * name_tfidf

        +

        0.35 * name_semantic

        +

        0.20 * fuzzy_scores

        +

        0.10 * phonetic_scores
    )


    # ========================================================
    # 5. SERVICE TF-IDF
    # ========================================================

    service_word_query = (
        service_word_vectorizer.transform(
            [description]
        )
    )

    service_word_scores = cosine_similarity(
        service_word_query,
        service_word_matrix
    ).flatten()


    service_char_query = (
        service_char_vectorizer.transform(
            [description_compact]
        )
    )

    service_char_scores = cosine_similarity(
        service_char_query,
        service_char_matrix
    ).flatten()


    service_tfidf = (

        0.50 * service_word_scores

        +

        0.50 * service_char_scores
    )


    # ========================================================
    # 6. SERVICE SEMANTIC
    # ========================================================

    service_query_embedding = (
        semantic_model.encode(
            [description],
            normalize_embeddings=True
        )
    )

    service_semantic = cosine_similarity(
        service_query_embedding,
        service_embeddings
    ).flatten()


    # ========================================================
    # 7. SERVICE SIMILARITY
    # ========================================================

    service_similarity = (

        0.50 * service_tfidf

        +

        0.50 * service_semantic
    )


    # ========================================================
    # 8. SIMILARITY DIFFERENCE
    # ========================================================

    similarity_difference = (
        name_semantic
        -
        name_tfidf
    )


    # ========================================================
    # 9. NICE CLASS MATCH
    # ========================================================

    class_scores = (

        df["nice_class_processed"]

        .apply(
            lambda x:
            class_match(
                nice_class,
                x
            )
        )

        .values
    )


    # ========================================================
    # 10. COMBINED SCORE
    # ========================================================

    combined_score = (

        0.50 * name_similarity

        +

        0.35 * service_similarity

        +

        0.15 * class_scores
    )


    # ========================================================
    # BUILD ML FEATURE DATASET
    # ========================================================

    ml_features = pd.DataFrame({

        "name_tfidf_similarity":
            name_tfidf,

        "name_semantic_similarity":
            name_semantic,

        "name_fuzzy_similarity":
            fuzzy_scores,

        "name_phonetic_similarity":
            phonetic_scores,

        "service_tfidf_similarity":
            service_tfidf,

        "service_semantic_similarity":
            service_semantic,

        "name_similarity":
            name_similarity,

        "service_similarity":
            service_similarity,

        "similarity_difference":
            similarity_difference,

        "class_match":
            class_scores,

        "combined_score":
            combined_score
    })


    # ========================================================
    # 11. RANDOM FOREST PREDICTION
    # ========================================================

    predicted_labels = (
        random_forest.predict(
            ml_features
        )
    )


    # ========================================================
    # 12. PREDICTION PROBABILITY
    # ========================================================

    prediction_probabilities = (
        random_forest.predict_proba(
            ml_features
        )
    )


    model_classes = (
        random_forest.classes_
    )


    max_probabilities = (
        prediction_probabilities.max(
            axis=1
        )
    )


    # ========================================================
    # BUILD RESULTS
    # ========================================================

    results = df.copy()


    results["name_tfidf_similarity"] = (
        name_tfidf
    )

    results["name_semantic_similarity"] = (
        name_semantic
    )

    results["name_fuzzy_similarity"] = (
        fuzzy_scores
    )

    results["name_phonetic_similarity"] = (
        phonetic_scores
    )

    results["service_tfidf_similarity"] = (
        service_tfidf
    )

    results["service_semantic_similarity"] = (
        service_semantic
    )

    results["name_similarity"] = (
        name_similarity
    )

    results["service_similarity"] = (
        service_similarity
    )

    results["similarity_difference"] = (
        similarity_difference
    )

    results["class_match"] = (
        class_scores
    )

    results["combined_score"] = (
        combined_score
    )

    results["risk_label"] = (
        predicted_labels
    )

    results["ml_confidence"] = (
        max_probabilities
    )


    # ========================================================
    # SORT BY COMBINED SCORE
    # ========================================================

    results = (
        results
        .sort_values(
            by="combined_score",
            ascending=False
        )
        .reset_index(drop=True)
    )


    # ========================================================
    # RETURN TOP 20
    # ========================================================

    return results.head(20).copy()


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 70)

    print(
        "TRADEMARK ANALYZER + RANDOM FOREST TEST"
    )

    print("=" * 70)


    trademark = input(
        "\nEnter trademark name: "
    ).strip()


    description = input(
        "Enter goods/services description: "
    ).strip()


    nice_class = input(
        "Enter Nice Class: "
    ).strip()


    results = analyze_trademark(
        trademark,
        description,
        nice_class
    )


    print("\n" + "=" * 70)

    print("TOP 20 CANDIDATES")

    print("=" * 70)


    for index, row in results.iterrows():

        print(
            f"\n{index + 1}. "
            f"{row['name_processed']}"
        )

        print(
            f"   Nice Class          : "
            f"{row['nice_class_processed']}"
        )

        print(
            f"   Name Similarity     : "
            f"{row['name_similarity']:.4f}"
        )

        print(
            f"   Service Similarity  : "
            f"{row['service_similarity']:.4f}"
        )

        print(
            f"   Class Match         : "
            f"{row['class_match']}"
        )

        print(
            f"   Combined Score      : "
            f"{row['combined_score']:.4f}"
        )

        print(
            f"   ML Risk             : "
            f"{row['risk_label']}"
        )

        print(
            f"   ML Confidence       : "
            f"{row['ml_confidence']:.2%}"
        )


    print("\n" + "=" * 70)

    print("NOTE")

    print("=" * 70)

    print(
        "Similarity scores and ML risk labels are "
        "prototype indicators, not legal conclusions."
    )
    print("=" * 70)

    print(
        "Scores are prototype similarity indicators, "
        "not legal conclusions."
    )