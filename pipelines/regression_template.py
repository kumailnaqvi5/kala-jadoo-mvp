"""
REGRESSION TEMPLATE
====================
Use this when the competition's target column is a NUMBER
(e.g. price, score, duration, quantity).

HOW TO USE ON COMPETITION DAY:
1. Copy the real dataset CSV into the data/ folder.
2. Edit the 2 settings below (DATA_PATH, TARGET_COLUMN).
3. Run:  python pipelines/regression_template.py
4. It trains, tunes, evaluates, and saves the model + feature info into models/,
   which app/app.py automatically picks up.
"""

import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from log_experiment import log_experiment, write_run_summary

# ---------------------------------------------------------------------------
# 1. SETTINGS — change these 2 lines for the real competition dataset
# ---------------------------------------------------------------------------
DATA_PATH = "practice_data/regression_sample.csv"
TARGET_COLUMN = "target"
MODEL_OUT_DIR = "models"

# ---------------------------------------------------------------------------
# 2. LOAD DATA + QUICK EDA
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print("\nColumn types:\n", df.dtypes)
print("\nMissing values per column:\n", df.isna().sum())
print("\nTarget summary:\n", df[TARGET_COLUMN].describe())

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

# Detect date-like text columns and convert them to a plain number (days since
# the earliest date) instead of letting them fall through to one-hot encoding,
# which would treat every unique date as its own category.
for col in X.select_dtypes(exclude="number").columns:
    parsed = pd.to_datetime(X[col], errors="coerce", format="mixed")
    if parsed.notna().mean() > 0.9:
        print(f"Treating '{col}' as a date column (converting to days-since-earliest).")
        X[col] = (parsed - parsed.min()).dt.days

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()

# Cap one-hot encoding for any single very high-cardinality text column — left
# uncapped, it would explode into hundreds of useless columns.
HIGH_CARDINALITY_LIMIT = 15

# ---------------------------------------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT (test is touched only once, at the end)
# ---------------------------------------------------------------------------
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
print(f"\nTrain: {len(X_train)}  Validation: {len(X_val)}  Test: {len(X_test)}")

# ---------------------------------------------------------------------------
# 4. PREPROCESSING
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
# 5. BASELINE MODEL
# ---------------------------------------------------------------------------
baseline = Pipeline([("prep", preprocessor), ("reg", LinearRegression())])
baseline.fit(X_train, y_train)
baseline_val_r2 = r2_score(y_val, baseline.predict(X_val))
print(f"\nBaseline (Linear Regression) validation R2: {baseline_val_r2:.3f}")

# ---------------------------------------------------------------------------
# 6. TWO STRONGER CANDIDATES + HYPERPARAMETER TUNING (tuned on TRAIN via
#    cross-validation) — compared against each other so the final pick is a
#    genuine comparison, not just "the default choice".
# ---------------------------------------------------------------------------
rf_pipeline = Pipeline([("prep", preprocessor), ("reg", RandomForestRegressor(random_state=42))])
rf_grid = {
    "reg__n_estimators": [100, 200],
    "reg__max_depth": [5, 10],
    "reg__min_samples_leaf": [2, 4],
}
rf_search = GridSearchCV(rf_pipeline, rf_grid, cv=5, scoring="r2", n_jobs=1)
rf_search.fit(X_train, y_train)

hgb_pipeline = Pipeline(
    [("prep", preprocessor), ("reg", HistGradientBoostingRegressor(random_state=42))]
)
hgb_grid = {
    "reg__max_depth": [None, 6],
    "reg__learning_rate": [0.05, 0.1],
    "reg__max_iter": [100, 150],
}
hgb_search = GridSearchCV(hgb_pipeline, hgb_grid, cv=5, scoring="r2", n_jobs=1)
hgb_search.fit(X_train, y_train)

# A third candidate: an averaging ensemble of the two tuned models above. Most
# teams stop at "pick the best single model" — an ensemble that genuinely beats
# both individual models (not just a bigger model) is a real differentiator,
# and it's still easy to justify: averaging smooths out each model's mistakes.
ensemble = VotingRegressor(
    estimators=[("rf", rf_search.best_estimator_), ("hgb", hgb_search.best_estimator_)]
)
ensemble_score = cross_val_score(ensemble, X_train, y_train, cv=5, scoring="r2", n_jobs=1).mean()
ensemble.fit(X_train, y_train)

candidates = [
    ("Random Forest", rf_search.best_score_, rf_search.best_estimator_),
    ("Gradient Boosting", hgb_search.best_score_, hgb_search.best_estimator_),
    ("Ensemble (RF + GB)", ensemble_score, ensemble),
]
candidates.sort(key=lambda c: c[1], reverse=True)
winner_name, winner_score, best_model = candidates[0]
runner_up_name, runner_up_score, _ = candidates[1]

print("\nModel comparison (5-fold cross-validated R2, train set only):")
for name, score, _ in candidates:
    print(f"  {name}: {score:.3f}")
print("  (Random Forest params:", rf_search.best_params_, ")")
print("  (Gradient Boosting params:", hgb_search.best_params_, ")")

justification = (
    "We compared Random Forest, Gradient Boosting, and an averaging ensemble of "
    "both (plus a Linear Regression baseline at {:.3f} R2) using 5-fold "
    "cross-validation on the training set only. {} scored highest ({:.3f} vs {:.3f} "
    "R2 for the runner-up), so we selected it. Hyperparameters were tuned via grid "
    "search over the same cross-validation, never against the validation or test "
    "sets, to avoid overfitting to any single split.".format(
        baseline_val_r2, winner_name, winner_score, runner_up_score
    )
)
print("\nJUSTIFICATION TEMPLATE — fill this in for judges:\n  '" + justification + "'")

# ---------------------------------------------------------------------------
# 7. CHECK FOR OVERFITTING — compare train vs validation error
# ---------------------------------------------------------------------------
train_rmse = np.sqrt(mean_squared_error(y_train, best_model.predict(X_train)))
val_rmse = np.sqrt(mean_squared_error(y_val, best_model.predict(X_val)))
print(f"\nTrain RMSE: {train_rmse:.3f}  Validation RMSE: {val_rmse:.3f}")
if val_rmse > train_rmse * 1.5:
    print("WARNING: validation error much higher than train error — possible overfitting.")

# ---------------------------------------------------------------------------
# 8. FINAL EVALUATION ON TEST SET — touched exactly once, here
# ---------------------------------------------------------------------------
y_pred = best_model.predict(X_test)
test_mse = mean_squared_error(y_test, y_pred)
test_rmse = np.sqrt(test_mse)
test_r2 = r2_score(y_test, y_pred)
print(f"\nFINAL TEST MSE: {test_mse:.3f}")
print(f"FINAL TEST RMSE: {test_rmse:.3f}")
print(f"FINAL TEST R2: {test_r2:.3f}")

os.makedirs(MODEL_OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 8b. EXPLAINABILITY — which features actually drive the winning model's
# predictions, measured directly on it (works the same whether the winner is
# RF, Gradient Boosting, or the ensemble). Judges explicitly reward
# "justification of chosen parameters and model" — this is the evidence.
# ---------------------------------------------------------------------------
perm = permutation_importance(
    best_model, X_val, y_val, scoring="r2", n_repeats=5, random_state=42, n_jobs=1
)
top_idx = perm.importances_mean.argsort()[::-1][:10]
top_features = X_val.columns[top_idx]
plt.figure(figsize=(8, 5))
plt.barh(top_features[::-1], perm.importances_mean[top_idx][::-1])
plt.xlabel("Drop in validation R2 when this feature is shuffled")
plt.title(f"Top features driving the {winner_name} model's predictions")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_OUT_DIR, "feature_importance.png"))
print(f"\nSaved feature importance chart to {MODEL_OUT_DIR}/feature_importance.png")
print("Top 3 features:", list(top_features[:3]))

# ---------------------------------------------------------------------------
# 8c. ERROR ANALYSIS — where the model gets it wrong, not just the headline
# score. Prepare to show/discuss this live; judges rarely see teams who looked.
# ---------------------------------------------------------------------------
residuals = y_test.values - y_pred
plt.figure(figsize=(7, 5))
plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(0, color="black", linewidth=1)
plt.xlabel("Predicted")
plt.ylabel("Residual (actual - predicted)")
plt.title("Residuals vs predicted (test set)")
plt.tight_layout()
plt.savefig(os.path.join(MODEL_OUT_DIR, "residuals.png"))
print(f"Saved residual plot to {MODEL_OUT_DIR}/residuals.png")

worst_idx = np.argsort(-np.abs(residuals))[:3]
error_examples_text = (
    X_test.iloc[worst_idx]
    .assign(actual=y_test.values[worst_idx], predicted=y_pred[worst_idx], error=residuals[worst_idx])
    .to_string()
)
print("\nLargest-error examples to have ready for judge Q&A ('where does it get it wrong?'):")
print(error_examples_text)

# ---------------------------------------------------------------------------
# 9. SAVE THE MODEL + METADATA — app/app.py reads this automatically
# ---------------------------------------------------------------------------
joblib.dump(best_model, os.path.join(MODEL_OUT_DIR, "model.joblib"))
metadata = {
    "task_type": "regression",
    "model_type": winner_name,
    "feature_names": numeric_features + categorical_features,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "categorical_options": {
        col: sorted(X[col].dropna().unique().tolist()) for col in categorical_features
    },
    "target_column": TARGET_COLUMN,
    "test_rmse": test_rmse,
    "test_r2": test_r2,
}
with open(os.path.join(MODEL_OUT_DIR, "metadata.json"), "w") as f:
    json.dump(metadata, f, indent=2)
print(f"Saved trained model + metadata to {MODEL_OUT_DIR}/ — the app will pick it up automatically.")

# ---------------------------------------------------------------------------
# 10. LOG THIS EXPERIMENT — one row in EXPERIMENT_LOG.md, every run, automatic.
# Also overwrite LATEST_RUN_SUMMARY.md — the file teammates with no code
# access read on GitHub instead.
# ---------------------------------------------------------------------------
log_experiment(DATA_PATH, TARGET_COLUMN, "regression", "R2", baseline_val_r2, winner_name, winner_score, test_r2)
write_run_summary(
    DATA_PATH,
    TARGET_COLUMN,
    "regression",
    [(name, score) for name, score, _ in candidates],
    justification,
    list(top_features[:5]),
    error_examples_text,
)
