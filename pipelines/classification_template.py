"""
CLASSIFICATION TEMPLATE
=======================
Use this when the competition's target column is a CATEGORY
(e.g. "approved/rejected", "disease/no disease", "spam/not spam").

HOW TO USE ON COMPETITION DAY:
1. Copy the real dataset CSV into the data/ folder.
2. Edit the 3 settings below (DATA_PATH, TARGET_COLUMN).
3. Run:  python pipelines/classification_template.py
4. It trains, tunes, evaluates, and saves the model + feature info into models/,
   which app/app.py automatically picks up.

Each stage below is labelled so you can explain what it does and why.
"""

import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# 1. SETTINGS — change these 3 lines for the real competition dataset
# ---------------------------------------------------------------------------
DATA_PATH = "practice_data/classification_sample.csv"
TARGET_COLUMN = "target"
MODEL_OUT_DIR = "models"

# ---------------------------------------------------------------------------
# 2. LOAD DATA + QUICK EDA
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print("\nColumn types:\n", df.dtypes)
print("\nMissing values per column:\n", df.isna().sum())
print("\nClass balance:\n", df[TARGET_COLUMN].value_counts(normalize=True))

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

# Detect date-like text columns (e.g. "2024-01-15") and convert them to a plain
# number (days since the earliest date) instead of letting them fall through to
# one-hot encoding, which would treat every unique date as its own category.
for col in X.select_dtypes(exclude="number").columns:
    parsed = pd.to_datetime(X[col], errors="coerce", format="mixed")
    if parsed.notna().mean() > 0.9:
        print(f"Treating '{col}' as a date column (converting to days-since-earliest).")
        X[col] = (parsed - parsed.min()).dt.days

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()

# Cap one-hot encoding for any single very high-cardinality text column (e.g. a
# free-text or near-unique ID-like field) — left uncapped, it would explode into
# hundreds of useless columns and risk both memory issues and overfitting.
HIGH_CARDINALITY_LIMIT = 15

# ---------------------------------------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT (test is touched only once, at the end)
# ---------------------------------------------------------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)
print(f"\nTrain: {len(X_train)}  Validation: {len(X_val)}  Test: {len(X_test)}")

# ---------------------------------------------------------------------------
# 4. PREPROCESSING — impute missing values, scale numbers, one-hot encode text
# ---------------------------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline(
                [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
            ),
            numeric_features,
        ),
        (
            "cat",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    (
                        "onehot",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            max_categories=HIGH_CARDINALITY_LIMIT,
                            sparse_output=False,
                        ),
                    ),
                ]
            ),
            categorical_features,
        ),
    ]
)

# ---------------------------------------------------------------------------
# 5. BASELINE MODEL — simple, fast, easy to explain to judges
# class_weight="balanced" matters if the real dataset's classes are uneven
# (e.g. 90% "no" / 10% "yes") — without it, accuracy can look good while the
# model just predicts the majority class every time.
# ---------------------------------------------------------------------------
baseline = Pipeline(
    [("prep", preprocessor), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]
)
baseline.fit(X_train, y_train)
baseline_val_acc = accuracy_score(y_val, baseline.predict(X_val))
print(f"\nBaseline (Logistic Regression) validation accuracy: {baseline_val_acc:.3f}")

# ---------------------------------------------------------------------------
# 6. TWO STRONGER CANDIDATES + HYPERPARAMETER TUNING (tuned on TRAIN via
#    cross-validation, never on the test set) — compared against each other so
#    the final pick is a genuine comparison, not just "the default choice".
# ---------------------------------------------------------------------------
rf_pipeline = Pipeline(
    [("prep", preprocessor), ("clf", RandomForestClassifier(random_state=42, class_weight="balanced"))]
)
rf_grid = {
    "clf__n_estimators": [100, 200],
    "clf__max_depth": [None, 5, 10],
    "clf__min_samples_leaf": [1, 2, 4],
}
rf_search = GridSearchCV(rf_pipeline, rf_grid, cv=5, scoring="f1_weighted", n_jobs=-1)
rf_search.fit(X_train, y_train)

hgb_pipeline = Pipeline(
    [("prep", preprocessor), ("clf", HistGradientBoostingClassifier(random_state=42, class_weight="balanced"))]
)
hgb_grid = {
    "clf__max_depth": [None, 6],
    "clf__learning_rate": [0.05, 0.1],
    "clf__max_iter": [100, 200],
}
hgb_search = GridSearchCV(hgb_pipeline, hgb_grid, cv=5, scoring="f1_weighted", n_jobs=-1)
hgb_search.fit(X_train, y_train)

candidates = [
    ("Random Forest", rf_search),
    ("Gradient Boosting", hgb_search),
]
candidates.sort(key=lambda c: c[1].best_score_, reverse=True)
winner_name, winner_search = candidates[0]
runner_up_name, runner_up_search = candidates[1]

print("\nModel comparison (5-fold cross-validated F1, train set only):")
for name, search in candidates:
    print(f"  {name}: {search.best_score_:.3f}  (best params: {search.best_params_})")

print("\nJUSTIFICATION TEMPLATE — fill this in for judges:")
print(
    "  'We compared Random Forest and Gradient Boosting (plus a Logistic Regression\n"
    "   baseline at {:.3f} accuracy) using 5-fold cross-validation on the training set\n"
    "   only. {} scored highest ({:.3f} vs {:.3f} F1), so we selected it. Hyperparameters\n"
    "   were tuned via grid search over the same cross-validation, never against the\n"
    "   validation or test sets, to avoid overfitting to any single split.'".format(
        baseline_val_acc, winner_name, winner_search.best_score_, runner_up_search.best_score_
    )
)

best_model = winner_search.best_estimator_

# ---------------------------------------------------------------------------
# 7. CHECK FOR OVERFITTING — compare train vs validation score
# ---------------------------------------------------------------------------
train_acc = accuracy_score(y_train, best_model.predict(X_train))
val_acc = accuracy_score(y_val, best_model.predict(X_val))
print(f"\nTrain accuracy: {train_acc:.3f}  Validation accuracy: {val_acc:.3f}")
if train_acc - val_acc > 0.10:
    print("WARNING: large gap between train and validation — possible overfitting.")

# ---------------------------------------------------------------------------
# 8. FINAL EVALUATION ON TEST SET — touched exactly once, here
# ---------------------------------------------------------------------------
y_pred = best_model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)
test_f1 = f1_score(y_test, y_pred, average="weighted")
print(f"\nFINAL TEST accuracy: {test_acc:.3f}")
print(f"FINAL TEST F1 (weighted): {test_f1:.3f}")

if y.nunique() == 2:
    y_proba = best_model.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, y_proba)
    print(f"FINAL TEST ROC-AUC: {test_auc:.3f}")

os.makedirs(MODEL_OUT_DIR, exist_ok=True)
ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title("Confusion Matrix (test set)")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_OUT_DIR, "classification_confusion_matrix.png"))
print(f"\nSaved confusion matrix to {MODEL_OUT_DIR}/classification_confusion_matrix.png")

# ---------------------------------------------------------------------------
# 9. SAVE THE MODEL + METADATA — app/app.py reads this automatically
# ---------------------------------------------------------------------------
joblib.dump(best_model, os.path.join(MODEL_OUT_DIR, "model.joblib"))
metadata = {
    "task_type": "classification",
    "feature_names": numeric_features + categorical_features,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "categorical_options": {
        col: sorted(X[col].dropna().unique().tolist()) for col in categorical_features
    },
    "target_column": TARGET_COLUMN,
    "test_accuracy": test_acc,
    "test_f1": test_f1,
}
with open(os.path.join(MODEL_OUT_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)
print(f"Saved trained model + metadata to {MODEL_OUT_DIR}/ — the app will pick it up automatically.")
