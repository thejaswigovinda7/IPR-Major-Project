from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import pandas as pd
import re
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

df["nlp_text"] = df["nlp_text"].fillna("").astype(str)


# ============================================================
# 2. NICE CLASS NAMES
# ============================================================

nice_classes = {
    "001": "Class 1 - Chemicals",
    "002": "Class 2 - Paints and colorants",
    "003": "Class 3 - Cosmetics and cleaning preparations",
    "004": "Class 4 - Industrial oils and fuels",
    "005": "Class 5 - Pharmaceuticals and medical preparations",
    "006": "Class 6 - Common metals and metal products",
    "007": "Class 7 - Machines and machine tools",
    "008": "Class 8 - Hand tools and implements",
    "009": "Class 9 - Scientific, electronic and computer goods",
    "010": "Class 10 - Medical and surgical apparatus",
    "011": "Class 11 - Lighting, heating and cooling apparatus",
    "012": "Class 12 - Vehicles",
    "013": "Class 13 - Firearms and ammunition",
    "014": "Class 14 - Jewelry and watches",
    "015": "Class 15 - Musical instruments",
    "016": "Class 16 - Paper and printed matter",
    "017": "Class 17 - Rubber and insulating materials",
    "018": "Class 18 - Leather goods and luggage",
    "019": "Class 19 - Building materials",
    "020": "Class 20 - Furniture and containers",
    "021": "Class 21 - Household utensils",
    "022": "Class 22 - Ropes, tents and textile fibers",
    "023": "Class 23 - Yarns and threads",
    "024": "Class 24 - Textiles and textile goods",
    "025": "Class 25 - Clothing, footwear and headwear",
    "026": "Class 26 - Lace, embroidery and decorative items",
    "027": "Class 27 - Carpets and floor coverings",
    "028": "Class 28 - Games, toys and sporting goods",
    "029": "Class 29 - Meat, fish, dairy and preserved foods",
    "030": "Class 30 - Coffee, tea, flour and food products",
    "031": "Class 31 - Agricultural products and animal food",
    "032": "Class 32 - Non-alcoholic beverages",
    "033": "Class 33 - Alcoholic beverages",
    "034": "Class 34 - Tobacco and smokers' articles",
    "035": "Class 35 - Advertising and business services",
    "036": "Class 36 - Financial and real estate services",
    "037": "Class 37 - Construction, repair and installation services",
    "038": "Class 38 - Telecommunications services",
    "039": "Class 39 - Transport and storage services",
    "040": "Class 40 - Treatment of materials",
    "041": "Class 41 - Education, entertainment and sporting services",
    "042": "Class 42 - Scientific, technology and computer services",
    "043": "Class 43 - Food, drink and temporary accommodation services",
    "044": "Class 44 - Medical, veterinary and agricultural services",
    "045": "Class 45 - Legal, security and personal services"
}


# ============================================================
# 3. TEXT NORMALIZATION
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


word_text = df["nlp_text"].apply(
    normalize_text
)

char_text = word_text.apply(
    compact_text
)


# ============================================================
# 4. WORD TF-IDF
# ============================================================

word_vectorizer = TfidfVectorizer(
    analyzer="word",
    ngram_range=(1, 2),
    min_df=1
)

word_matrix = word_vectorizer.fit_transform(
    word_text
)


# ============================================================
# 5. CHARACTER TF-IDF
# ============================================================

char_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=1
)

char_matrix = char_vectorizer.fit_transform(
    char_text
)


# ============================================================
# 6. USER QUERY
# ============================================================

query = input(
    "\nEnter trademark name: "
).strip()

query_word = normalize_text(query)
query_char = compact_text(query)


# ============================================================
# 7. QUERY VECTORS
# ============================================================

word_query_vector = word_vectorizer.transform(
    [query_word]
)

char_query_vector = char_vectorizer.transform(
    [query_char]
)


# ============================================================
# 8. CALCULATE SIMILARITY
# ============================================================

word_similarity = cosine_similarity(
    word_query_vector,
    word_matrix
).flatten()

char_similarity = cosine_similarity(
    char_query_vector,
    char_matrix
).flatten()


# ============================================================
# 9. FINAL TF-IDF SCORE
# ============================================================

similarities = (
    0.50 * word_similarity
    +
    0.50 * char_similarity
)


# ============================================================
# 10. TOP 10 RESULTS
# ============================================================

top_indices = similarities.argsort()[::-1][:10]


# ============================================================
# 11. DISPLAY RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("TOP 10 SIMILAR TRADEMARKS")
print("=" * 70)

print("\nProposed Trademark:", query)

print("\n")


for rank, index in enumerate(
    top_indices,
    start=1
):

    trademark = df.iloc[index]["trademark_name"]

    class_code = df.iloc[index]["nice_class"]

    class_name = nice_classes.get(
        str(class_code).zfill(3),
        f"Class {class_code}"
    )

    score = similarities[index]

    print(
        f"{rank}. {trademark} | "
        f"{class_name} | "
        f"TF-IDF Similarity: {score:.4f}"
    )


print("\n")
print("=" * 70)
print("TF-IDF SEARCH COMPLETED")
print("=" * 70)