from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS_DIR = PROJECT_ROOT / "Datasets"
TRADEMARK_DIR = DATASETS_DIR / "Trademark"
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# PATHS
# ============================================================

INPUT_FILE = TRADEMARK_DIR / "Processed" / "trademark_pseudo_training_500.csv"

MODEL_DIR = TRADEMARK_DIR / "Models"

os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# LOAD DATASET
# ============================================================

print("\n==============================================")
print("LOADING PSEUDO TRAINING DATA")
print("==============================================")

df = pd.read_csv(INPUT_FILE)

print("Dataset shape:", df.shape)


# ============================================================
# FEATURES
# ============================================================

FEATURES = [
    "name_tfidf_similarity",
    "name_semantic_similarity",
    "name_fuzzy_similarity",
    "name_phonetic_similarity",

    "service_tfidf_similarity",
    "service_semantic_similarity",

    "name_similarity",
    "service_similarity",

    "similarity_difference",

    "class_match",

    "combined_score"
]


TARGET = "risk_label"


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

print("\nChecking required columns...")

missing_columns = [
    col for col in FEATURES + [TARGET]
    if col not in df.columns
]

if missing_columns:

    raise ValueError(
        "Missing columns:\n"
        + "\n".join(missing_columns)
    )


print("All required columns found.")


# ============================================================
# PREPARE X AND Y
# ============================================================

X = df[FEATURES].copy()

y = df[TARGET].copy()


# Convert feature columns to numeric
X = X.apply(
    pd.to_numeric,
    errors="coerce"
)


# Handle missing values
X = X.fillna(0)


print("\nFeature count:", len(FEATURES))

print("\nFeatures used:")

for feature in FEATURES:
    print("-", feature)


print("\nTarget distribution:")

print(y.value_counts())


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

print("\n==============================================")
print("TRAIN / TEST SPLIT")
print("==============================================")


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))


# ============================================================
# MODELS
# ============================================================

models = {

    "Logistic Regression": Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ]),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        max_depth=8
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        max_depth=10,
        class_weight="balanced"
    )
}


# ============================================================
# TRAIN MODELS
# ============================================================

results = {}


for model_name, model in models.items():

    print("\n")
    print("====================================================")
    print(model_name)
    print("====================================================")


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.fit(
        X_train,
        y_train
    )


    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    y_pred = model.predict(
        X_test
    )


    # --------------------------------------------------------
    # ACCURACY
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )


    results[model_name] = accuracy


    print(
        f"\nAccuracy: {accuracy:.4f}"
    )


    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=["High", "Medium", "Low"],
            zero_division=0
        )
    )


    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    print("Confusion Matrix:")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=["High", "Medium", "Low"]
    )

    print(
        pd.DataFrame(
            cm,
            index=["Actual High",
                   "Actual Medium",
                   "Actual Low"],
            columns=["Pred High",
                     "Pred Medium",
                     "Pred Low"]
        )
    )


# ============================================================
# SAVE MODELS
# ============================================================

print("\n")
print("====================================================")
print("SAVING MODELS")
print("====================================================")


# Train and save final versions using ALL 500 records
for model_name, model in models.items():

    model.fit(
        X,
        y
    )


# Logistic Regression
joblib.dump(
    models["Logistic Regression"],
    os.path.join(
        MODEL_DIR,
        "logistic_regression.pkl"
    )
)


# Decision Tree
joblib.dump(
    models["Decision Tree"],
    os.path.join(
        MODEL_DIR,
        "decision_tree.pkl"
    )
)


# Random Forest
joblib.dump(
    models["Random Forest"],
    os.path.join(
        MODEL_DIR,
        "random_forest.pkl"
    )
)


print(
    "\nModels saved successfully:"
)

print(
    os.path.join(
        MODEL_DIR,
        "logistic_regression.pkl"
    )
)

print(
    os.path.join(
        MODEL_DIR,
        "decision_tree.pkl"
    )
)

print(
    os.path.join(
        MODEL_DIR,
        "random_forest.pkl"
    )
)


# ============================================================
# RESULTS SUMMARY
# ============================================================

print("\n")
print("====================================================")
print("MODEL COMPARISON")
print("====================================================")


for model_name, accuracy in results.items():

    print(
        f"{model_name:<25} : "
        f"{accuracy:.4f}"
    )


# ============================================================
# BEST MODEL
# ============================================================

best_model = max(
    results,
    key=results.get
)

print("\nBest model:", best_model)

print(
    "Best test accuracy:",
    f"{results[best_model]:.4f}"
)


# ============================================================
# RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

rf = models["Random Forest"]

importance = rf.feature_importances_

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": importance
})


importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)


print("\n")
print("====================================================")
print("RANDOM FOREST FEATURE IMPORTANCE")
print("====================================================")

print(
    importance_df.to_string(
        index=False
    )
)


print("\n")
print("====================================================")
print("ML TRAINING COMPLETED")
print("====================================================")