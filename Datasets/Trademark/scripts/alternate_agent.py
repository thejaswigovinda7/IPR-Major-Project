
import sys
from pathlib import Path

import pandas as pd

# Ensure scripts in this folder can import each other
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from trademark_analyzer import analyze_trademark
from llm_trademark import (
    generate_trademark_analysis,
    generate_alternative_names,
)


# ============================================================
# HELPERS
# ============================================================

def find_column(results, *names):
    """Return the first available column name."""
    for name in names:
        if name in results.columns:
            return name
    return None


def numeric_column(results, *names):
    """Return a numeric Series, or zeros if no column exists."""
    column = find_column(results, *names)

    if column is None:
        return pd.Series(0.0, index=results.index)

    return pd.to_numeric(
        results[column], errors="coerce"
    ).fillna(0.0)


def print_value(label, value):
    """Print numeric values consistently."""
    try:
        print(f"{label:<27}: {float(value):.4f}")
    except (TypeError, ValueError):
        print(f"{label:<27}: {value}")


# ============================================================
# DISPLAY SIMILAR TRADEMARKS
# ============================================================

def display_analysis(results):
    print("\n" + "=" * 70)
    print("TOP SIMILAR TRADEMARKS")
    print("=" * 70)

    if results is None or results.empty:
        print("No trademark candidates were returned.")
        return

    name_col = find_column(
        results,
        "name_processed", "trademark_name", "mark_name", "name"
    )
    class_col = find_column(
        results,
        "nice_class_processed", "nice_class", "class"
    )
    name_tfidf_col = find_column(
        results, "name_tfidf", "name_tfidf_similarity"
    )
    name_semantic_col = find_column(
        results, "name_semantic", "name_semantic_similarity"
    )
    service_tfidf_col = find_column(
        results, "service_tfidf", "service_tfidf_similarity"
    )
    service_semantic_col = find_column(
        results, "service_semantic", "service_semantic_similarity"
    )
    score_col = find_column(
        results, "combined_score", "final_score"
    )
    risk_col = find_column(
        results, "risk_level", "risk_label", "predicted_risk"
    )
    confidence_col = find_column(
        results, "ml_confidence", "confidence"
    )

    for rank, (_, row) in enumerate(results.head(20).iterrows(), 1):
        name = row.get(name_col, "Unknown") if name_col else "Unknown"
        nice_class = row.get(class_col, "N/A") if class_col else "N/A"

        print(f"\n{rank}. {name}")
        print(f"   Nice Class                 : {nice_class}")

        metrics = [
            ("Name TF-IDF", name_tfidf_col),
            ("Name Semantic", name_semantic_col),
            ("Name Similarity",
             find_column(results, "name_similarity")),
            ("Service TF-IDF", service_tfidf_col),
            ("Service Semantic", service_semantic_col),
            ("Service Similarity",
             find_column(results, "service_similarity")),
            ("Class Match", find_column(results, "class_match")),
            ("Combined Score", score_col),
        ]

        for label, column in metrics:
            if column is not None:
                print_value(f"   {label}", row[column])

        if risk_col is not None:
            print(f"   {'Prototype Risk':<27}: {row[risk_col]}")

        if confidence_col is not None:
            confidence = row[confidence_col]
            try:
                confidence = float(confidence)
                if confidence > 1:
                    confidence /= 100
                print(f"   {'ML Confidence':<27}: {confidence:.2%}")
            except (TypeError, ValueError):
                print(f"   {'ML Confidence':<27}: {confidence}")

    print("\nNote: Similarity and ML risk are experimental indicators,")
    print("not legal conclusions about trademark infringement.")


# ============================================================
# AGENT DECISION
# ============================================================

def decide_if_alternatives_are_needed(results):
    print("\n" + "=" * 70)
    print("AGENT EVIDENCE CHECK")
    print("=" * 70)

    if results is None or results.empty:
        print("No results available. Alternatives cannot be decided.")
        return False

    required = [
        "name_similarity",
        "service_similarity",
        "class_match",
    ]
    missing = [
        column for column in required
        if column not in results.columns
    ]

    score_col = find_column(results, "combined_score", "final_score")
    if score_col is None:
        missing.append("combined_score or final_score")

    if missing:
        raise ValueError(
            "Missing required analyzer columns: "
            + ", ".join(missing)
            + "\nAvailable columns: "
            + ", ".join(results.columns)
        )

    name_similarity = numeric_column(results, "name_similarity")
    service_similarity = numeric_column(results, "service_similarity")
    overall_score = numeric_column(results, score_col)
    class_match = numeric_column(results, "class_match")

    same_class = results.loc[class_match == 1]

    highest_name = float(name_similarity.max())
    highest_service = float(service_similarity.max())
    highest_score = float(overall_score.max())

    if not same_class.empty:
        highest_same_class_name = float(
            numeric_column(same_class, "name_similarity").max()
        )
        highest_same_class_score = float(
            numeric_column(same_class, score_col).max()
        )
    else:
        highest_same_class_name = 0.0
        highest_same_class_score = 0.0

    # Experimental screening thresholds, not legal standards.
    evidence = {
        "Strong name similarity": highest_name >= 0.50,
        "Strong goods/services similarity": highest_service >= 0.40,
        "Strong overall score": highest_score >= 0.40,
        "Strong same-class evidence": (
            highest_same_class_name >= 0.30
            and highest_same_class_score >= 0.30
        ),
    }

    print_value("Highest Name Similarity", highest_name)
    print_value("Highest Service Similarity", highest_service)
    print_value("Highest Combined Score", highest_score)
    print_value("Highest Same-Class Name", highest_same_class_name)
    print_value("Highest Same-Class Score", highest_same_class_score)

    print("\nEvidence rules:")
    for label, detected in evidence.items():
        print(f"   {label:<38}: {'YES' if detected else 'NO'}")

    alternatives_needed = any(evidence.values())

    print("\n" + "-" * 70)
    if alternatives_needed:
        print("AGENT DECISION: SIMILARITY EVIDENCE DETECTED")
        print("Alternative name exploration is recommended.")
    else:
        print("AGENT DECISION: NO STRONG EVIDENCE UNDER CURRENT RULES")
        print("This does not establish that the mark is legally safe.")
    print("-" * 70)

    return alternatives_needed


# ============================================================
# MAIN AGENT
# ============================================================

def run_agent():
    print("\n" + "=" * 70)
    print("IPR TRADEMARK ANALYSIS AND RECOMMENDATION AGENT")
    print("LLM Provider: Groq")
    print("=" * 70)

    trademark_name = input("\nEnter proposed trademark: ").strip()
    description = input("Enter goods/services description: ").strip()
    nice_class = input("Enter Nice Class: ").strip()

    if not trademark_name or not description or not nice_class:
        print("\nError: Trademark, description, and Nice Class are required.")
        return

    # STEP 1: Run the existing local analyzer
    print("\n[STEP 1] Running trademark analyzer...")

    try:
        results = analyze_trademark(
            trademark_name,
            description,
            nice_class,
        )
    except Exception as exc:
        print(f"\nTrademark analyzer failed: {exc}")
        return

    if results is None or not isinstance(results, pd.DataFrame):
        print("Error: Analyzer did not return a pandas DataFrame.")
        return

    print(f"Analyzer returned {len(results)} candidates.")

    if results.empty:
        print("No candidates found. Groq explanation will be skipped.")
        return

    # STEP 2: Display actual analyzer results
    print("\n[STEP 2] Displaying similarity and ML results...")
    display_analysis(results)

    # STEP 3: Agent evaluates the evidence
    print("\n[STEP 3] Evaluating evidence...")
    try:
        alternatives_needed = decide_if_alternatives_are_needed(results)
    except ValueError as exc:
        print(f"\nAgent decision error: {exc}")
        return

    # STEP 4: Ask Groq to explain the actual analyzer results
    print("\n[STEP 4] Requesting Groq explanation...")

    try:
        groq_result = generate_trademark_analysis(
            trademark_name=trademark_name,
            description=description,
            nice_class=nice_class,
            analyzer_results=results,
        )

        print("\n" + "=" * 70)
        print("GROQ TRADEMARK ANALYSIS")
        print("=" * 70)
        print(groq_result or "Groq returned an empty response.")

    except Exception as exc:
        print(f"\nGroq analysis failed: {exc}")
        print("Local similarity and ML results remain available.")

    # STEP 5: Report the next action

    # STEP 5: Generate and screen alternative trademark names
    print("\n" + "=" * 70)
    print("STEP 5: ALTERNATIVE TRADEMARK RECOMMENDATIONS")
    print("=" * 70)

    if alternatives_needed:
        try:
            print("\n[5A] Asking Groq to generate alternative names...")

            alternatives = generate_alternative_names(
                trademark_name=trademark_name,
                description=description,
                nice_class=nice_class,
                count=5
            )

            print(f"\nGenerated {len(alternatives)} alternative names.")

            print("\n[5B] Screening alternatives against the local dataset...")

            screened = []

            for item in alternatives:
                alternative = item["name"]

                print(f"\nChecking: {alternative}")

                try:
                    candidate_results = analyze_trademark(
                        alternative,
                        description,
                        nice_class
                    )

                    if (
                        candidate_results is None
                        or candidate_results.empty
                    ):
                        print("   No matching candidates returned.")
                        continue

                    score_col = find_column(
                        candidate_results,
                        "combined_score",
                        "final_score"
                    )

                    if score_col is None:
                        print("   Combined score unavailable; skipped.")
                        continue

                    scores = numeric_column(
                        candidate_results,
                        score_col
                    )

                    best_idx = scores.idxmax()
                    best_row = candidate_results.loc[best_idx]
                    best_score = float(scores.loc[best_idx])

                    name_col = find_column(
                        candidate_results,
                        "name_processed",
                        "trademark_name",
                        "mark_name",
                        "name"
                    )

                    risk_col = find_column(
                        candidate_results,
                        "risk_level",
                        "risk_label",
                        "predicted_risk"
                    )

                    best_match = (
                        str(best_row[name_col])
                        if name_col is not None
                        else "Unknown"
                    )

                    risk = (
                        str(best_row[risk_col])
                        if risk_col is not None
                        else "Unavailable"
                    )

                    screened.append({
                        "name": alternative,
                        "reason": item.get("reason", ""),
                        "score": best_score,
                        "best_match": best_match,
                        "risk": risk
                    })

                except Exception as exc:
                    print(f"   Screening failed: {exc}")

            # Lower maximum combined similarity is preferable
            # within this local dataset; it does not prove safety.
            screened.sort(key=lambda x: x["score"])

            print("\n" + "=" * 70)
            print("SCREENED ALTERNATIVE NAMES")
            print("=" * 70)

            if not screened:
                print("No alternatives could be screened successfully.")
            else:
                for rank, item in enumerate(screened, 1):
                    print(f"\n{rank}. {item['name']}")
                    print(f"   Reason             : {item['reason']}")
                    print(f"   Highest match      : {item['best_match']}")
                    print(f"   Combined similarity: {item['score']:.4f}")
                    print(f"   Prototype ML risk  : {item['risk']}")

                print("\nRanking is based on combined similarity in the")
                print("local dataset, not legal availability or clearance.")

        except Exception as exc:
            print(f"\nAlternative generation failed: {exc}")
            print("The original trademark analysis is still available.")

    else:
        print("No alternative generation triggered by current rules.")
        print("Review the original analysis manually.")

    print("\nAnalysis completed.")
    print("This prototype provides research and decision support,")
    print("not legal advice.")


if __name__ == "__main__":
    run_agent()
