
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = PROJECT_ROOT / "models" / "patent_tfidf.pkl"

TOP_N = 10
MAX_DESCRIPTION_CHARS = 1200


def get_patent_description(patent):
    """Return the best available readable patent description."""

    for field in ("abstract", "full_description", "claims"):
        value = patent.get(field)

        if value and str(value).strip():
            return str(value).strip()

    return "Description not available."


def main():
    print("Loading patent TF-IDF pipeline...")

    if not MODEL_FILE.exists():
        print(f"Model file not found: {MODEL_FILE}")
        return

    # The saved model is a dictionary containing all three objects.
    model_data = joblib.load(MODEL_FILE)

    required_keys = {"vectorizer", "tfidf_matrix", "patents"}
    if not isinstance(model_data, dict):
        print("Error: the saved model is not a dictionary.")
        return

    missing_keys = required_keys - model_data.keys()
    if missing_keys:
        print(f"Error: missing model entries: {sorted(missing_keys)}")
        return

    vectorizer = model_data["vectorizer"]
    patent_vectors = model_data["tfidf_matrix"]
    patents = model_data["patents"]

    print(f"Loaded {len(patents)} patents.")

    if len(patents) == 0:
        print("No patent records found.")
        return

    if patent_vectors.shape[0] != len(patents):
        print("Error: patent records and TF-IDF matrix have different sizes.")
        return

    query = input("\nEnter your invention description: ").strip()

    if not query:
        print("Please enter a non-empty description.")
        return

    # Transform the user query using the existing fitted vectorizer.
    query_vector = vectorizer.transform([query])

    if query_vector.nnz == 0:
        print(
            "\nNo query terms matched the TF-IDF vocabulary. "
            "Try a more detailed technical description using terms "
            "likely to appear in patent titles, abstracts, or claims."
        )
        return

    # Calculate similarity against all saved patent vectors.
    scores = cosine_similarity(query_vector, patent_vectors).ravel()

    # Return the top 10 in descending similarity order.
    top_indices = np.argsort(scores)[::-1][:min(TOP_N, len(patents))]

    print("\n" + "=" * 80)
    print(f"TOP {len(top_indices)} SIMILAR PATENTS")
    print("=" * 80)

    for rank, idx in enumerate(top_indices, start=1):
        patent = patents[int(idx)]
        score = float(scores[idx])

        title = patent.get("title") or "Title unavailable"
        application_number = patent.get("application_number") or "N/A"
        publication_number = patent.get("publication_number") or "N/A"

        description = get_patent_description(patent)
        excerpt = description[:MAX_DESCRIPTION_CHARS]

        if len(description) > MAX_DESCRIPTION_CHARS:
            excerpt += "..."

        print(f"\nRank {rank}")
        print(f"Title              : {title}")
        print(f"Similarity         : {score:.2%}")
        print(f"Application Number : {application_number}")
        print(f"Publication Number : {publication_number}")
        print(f"\nDescription:\n{excerpt}")
        print("-" * 80)

    print(
        "\nNOTE: These are text-similarity results from the local dataset. "
        "Similarity scores are not legal conflict probabilities or "
        "legal conclusions."
    )


if __name__ == "__main__":
    main()
