
import sys
import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "Datasets"
SCRIPTS_DIR = DATASETS_DIR / "Trademark" / "scripts"

if not SCRIPTS_DIR.exists():
    raise RuntimeError(
        f"Trademark scripts folder not found: {SCRIPTS_DIR}"
    )

sys.path.insert(0, str(SCRIPTS_DIR))

# Existing project modules
from trademark_analyzer import analyze_trademark
from llm_trademark import (
    generate_trademark_analysis,
    generate_alternative_names,
    is_groq_configured,
)

# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(title="IPR Trademark Analysis API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TrademarkRequest(BaseModel):
    trademark_name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    nice_class: str = Field(min_length=1)


@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "trademark-api"}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_numeric_column(results, column):
    if column not in results.columns:
        return pd.Series(0.0, index=results.index)

    return pd.to_numeric(
        results[column], errors="coerce"
    ).fillna(0.0)


def should_generate_alternatives(results):
    """
    Experimental evidence rules.
    These are project thresholds, not legal standards.
    """

    required = [
        "name_similarity",
        "service_similarity",
        "class_match",
        "combined_score",
    ]

    missing = [
        column for column in required
        if column not in results.columns
    ]

    if missing:
        raise ValueError(
            "Missing analyzer columns: " + ", ".join(missing)
        )

    name_similarity = get_numeric_column(
        results, "name_similarity"
    )
    service_similarity = get_numeric_column(
        results, "service_similarity"
    )
    combined_score = get_numeric_column(
        results, "combined_score"
    )
    class_match = get_numeric_column(
        results, "class_match"
    )

    same_class = results.loc[class_match == 1]

    highest_same_class_name = (
        get_numeric_column(
            same_class, "name_similarity"
        ).max()
        if not same_class.empty else 0.0
    )

    highest_same_class_score = (
        get_numeric_column(
            same_class, "combined_score"
        ).max()
        if not same_class.empty else 0.0
    )

    evidence = {
        "strong_name_similarity":
            name_similarity.max() >= 0.50,

        "strong_service_similarity":
            service_similarity.max() >= 0.40,

        "strong_overall_score":
            combined_score.max() >= 0.40,

        "strong_same_class_evidence": (
            highest_same_class_name >= 0.30
            and highest_same_class_score >= 0.30
        ),
    }

    return any(evidence.values()), evidence


def screen_alternative(name, reason, description, nice_class):
    """
    Screen one Groq-generated name using the existing analyzer.
    """

    candidate_results = analyze_trademark(
        name,
        description,
        nice_class,
    )

    if (
        candidate_results is None
        or candidate_results.empty
    ):
        return None

    score_column = (
        "combined_score"
        if "combined_score" in candidate_results.columns
        else "final_score"
    )

    if score_column not in candidate_results.columns:
        return None

    scores = get_numeric_column(
        candidate_results, score_column
    )

    best_index = scores.idxmax()
    best_row = candidate_results.loc[best_index]

    name_column = next(
        (
            column for column in [
                "name_processed",
                "trademark_name",
                "mark_name",
                "name",
            ]
            if column in candidate_results.columns
        ),
        None,
    )

    risk_column = next(
        (
            column for column in [
                "risk_label",
                "risk_level",
                "predicted_risk",
            ]
            if column in candidate_results.columns
        ),
        None,
    )

    return {
        "name": name,
        "reason": reason,
        "closest_match_similarity": float(scores.loc[best_index]),
        "best_match": (
            str(best_row[name_column])
            if name_column else "Unknown"
        ),
        "closest_match_ml_classification": (
            str(best_row[risk_column])
            if risk_column else "Unavailable"
        ),
    }


# ============================================================
# MAIN TRADEMARK ANALYSIS API
# ============================================================

@app.post("/api/analyze/trademark")
def analyze(request: TrademarkRequest):

    try:
        # STEP 1: Existing trademark similarity + ML analyzer

        results = analyze_trademark(
            request.trademark_name,
            request.description,
            request.nice_class,
        )

        if results is None or results.empty:
            warnings = []
            if not is_groq_configured():
                warnings.append(
                    "AI features are unavailable because GROQ_API_KEY is not "
                    "configured in the project-root .env file."
                )
            return {
                "source": "local_trademark_analyzer",
                "count": 0,
                "query": {
                    "trademark_name": request.trademark_name,
                    "description": request.description,
                    "nice_class": request.nice_class,
                },
                "results": [],
                "ai_explanation": None,
                "alternatives": [],
                "warnings": warnings + ["No trademark candidates were returned."],
                "notice": "Experimental decision support, not legal advice.",
            }

        # STEP 2: Prepare actual results for frontend

        display_columns = {
            "name_processed": "trademark_name",
            "status": "status",
            "nice_class_processed": "nice_class",
            "goods_services_processed": "description",
            "combined_text": "goods_services_details",
            "name_tfidf_similarity": "name_tfidf_similarity",
            "name_semantic_similarity": "name_semantic_similarity",
            "name_fuzzy_similarity": "name_fuzzy_similarity",
            "name_phonetic_similarity": "name_phonetic_similarity",
            "name_similarity": "name_similarity",
            "service_similarity": "service_similarity",
            "class_match": "class_match",
            "combined_score": "combined_score",
            "risk_label": "risk_label",
            "ml_confidence": "ml_confidence",
        }

        available_columns = {
            source: target
            for source, target in display_columns.items()
            if source in results.columns
        }

        clean_results = results[
            list(available_columns.keys())
        ].rename(columns=available_columns).copy()

        records = json.loads(
            clean_results.to_json(orient="records")
        )

        # STEP 3: Initialize AI response fields

        ai_explanation = None
        alternatives = []
        warnings = []

        if not is_groq_configured():
            warnings.append(
                "AI features are unavailable because GROQ_API_KEY is not "
                "configured in the project-root .env file."
            )

        # STEP 4: Generate Groq AI explanation

        if is_groq_configured():
            try:
                ai_explanation = generate_trademark_analysis(
                    trademark_name=request.trademark_name,
                    description=request.description,
                    nice_class=request.nice_class,
                    analyzer_results=results,
                )

            except Exception as exc:
                print(f"Groq explanation failed: {type(exc).__name__}")
                warnings.append(
                    "AI explanation could not be generated. Check Groq "
                    "configuration and backend connectivity."
                )

        # STEP 5: Decide whether alternatives are needed

        try:
            alternatives_needed, evidence = (
                should_generate_alternatives(results)
            )

            print("Alternative evidence:", evidence)

        except Exception as exc:
            print(f"Alternative decision failed: {exc}")
            alternatives_needed = False
            warnings.append(
                "Alternative recommendation decision could not be completed."
            )

        # STEP 6: Generate and screen alternatives

        if alternatives_needed and is_groq_configured():

            try:
                generated_names = generate_alternative_names(
                    trademark_name=request.trademark_name,
                    description=request.description,
                    nice_class=request.nice_class,
                    count=5,
                )

                for item in generated_names:

                    try:
                        screened = screen_alternative(
                            name=item["name"],
                            reason=item.get("reason", ""),
                            description=request.description,
                            nice_class=request.nice_class,
                        )

                        if screened is not None:
                            alternatives.append(screened)

                    except Exception as exc:
                        print(
                            f"Alternative screening failed "
                            f"for {item.get('name')}: {exc}"
                        )

                # Lower maximum local similarity ranks first.
                alternatives.sort(
                    key=lambda item: item["closest_match_similarity"]
                )

            except Exception as exc:
                print(f"Alternative generation failed: {type(exc).__name__}")
                warnings.append(
                    "Alternative trademark recommendations "
                    "could not be generated or screened."
                )

        # STEP 7: Return complete response to React frontend

        return {
            "source": "local_trademark_analyzer",
            "count": len(records),

            "query": {
                "trademark_name": request.trademark_name,
                "description": request.description,
                "nice_class": request.nice_class,
            },

            "results": records,

            "ai_explanation": ai_explanation,

            "alternatives": alternatives,

            "warnings": warnings,

            "notice": (
                "Experimental decision-support results. "
                "Similarity scores and ML predictions are not "
                "legal conclusions or verified legal clearance."
            ),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        print(f"Trademark analysis failed: {exc}")

        raise HTTPException(
            status_code=500,
            detail=(
                "Trademark analysis failed. "
                "Check the backend terminal."
            ),
        ) from exc
