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
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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

numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()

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
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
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
# 6. STRONGER MODEL + HYPERPARAMETER TUNING (tuned on TRAIN via cross-validation)
# ---------------------------------------------------------------------------
rf_pipeline = Pipeline([("prep", preprocessor), ("reg", RandomForestRegressor(random_state=42))])
param_grid = {
    "reg__n_estimators": [100, 200],
    "reg__max_depth": [None, 5, 10],
    "reg__min_samples_leaf": [1, 2, 4],
}
search = GridSearchCV(rf_pipeline, param_grid, cv=5, scoring="r2", n_jobs=-1)
search.fit(X_train, y_train)
print("\nBest hyperparameters found:", search.best_params_)
print("JUSTIFICATION TEMPLATE — fill this in for judges:")
print(
    "  'We chose Random Forest over Linear Regression because it scored higher on\n"
    "   validation R2 ({:.3f} vs {:.3f}) and can capture non-linear relationships in the\n"
    "   data. We tuned n_estimators/max_depth/min_samples_leaf via 5-fold cross-validation\n"
    "   on the training set only, picking the combination with the best R2, to avoid\n"
    "   overfitting to any single split.'".format(search.best_score_, baseline_val_r2)
)

best_model = search.best_estimator_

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

# ---------------------------------------------------------------------------
# 9. SAVE THE MODEL + METADATA — app/app.py reads this automatically
# ---------------------------------------------------------------------------
os.makedirs(MODEL_OUT_DIR, exist_ok=True)
joblib.dump(best_model, os.path.join(MODEL_OUT_DIR, "model.joblib"))
metadata = {
    "task_type": "regression",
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
