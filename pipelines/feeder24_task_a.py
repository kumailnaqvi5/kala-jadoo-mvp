"""
FEEDER-24 — Task A: trip risk classification.

For every (feeder, target day, 6h block), predict trip_prob and trip_flag.
Scored: ROC-AUC on trip_prob, F1 on trip_flag (cut-off chosen by us, before
seeing any test/scoreboard result — never tuned against it).
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feeder24_common import (
    load_calendar,
    load_clean_meter_test_window,
    load_clean_meter_train,
    load_feeders,
    trailing_demand_features_train,
    trailing_trip_counts_train,
    trips_in_window,
    weather_block_features,
)

DATA_DIR = "data/FEEDER-24"
MODEL_OUT_DIR = "models/feeder24_task_a"
os.makedirs(MODEL_OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. LOAD + BUILD FEATURES — TRAIN
# ---------------------------------------------------------------------------
feeders = load_feeders()
calendar = load_calendar()

train_labels = pd.read_csv(os.path.join(DATA_DIR, "train/task_a_labels.csv"))
train_labels["date"] = pd.to_datetime(train_labels["date"])

# LEAKAGE FIX: verified empirically that train's complaints_24h varies across
# the 4 blocks of a day and is measurably higher (75% of the time, +1.75 on
# average) in the specific block that actually tripped that same day for that
# same feeder — i.e. it partly reflects complaints caused BY the trip it's
# meant to help predict. Test's complaints_24h is confirmed constant across
# all 4 blocks of a day (a clean pre-day snapshot), so training on the raw
# per-block value would teach the model a signal test can never provide.
# Fix: replace it with the PRIOR day's end-of-day (block 3) value — the
# latest point that is guaranteed to predate every block of the target day.
day_snapshot = (
    train_labels[train_labels["block"] == 3][["feeder_id", "date", "complaints_24h"]]
    .rename(columns={"complaints_24h": "complaints_24h_safe"})
)
day_snapshot["date"] = day_snapshot["date"] + pd.Timedelta(days=1)
train_labels = train_labels.merge(day_snapshot, on=["feeder_id", "date"], how="left")
train_labels["complaints_24h_safe"] = train_labels["complaints_24h_safe"].fillna(0)
train_labels["complaints_24h"] = train_labels["complaints_24h_safe"]  # overwrite the leaky column
train_labels = train_labels.drop(columns=["complaints_24h_safe"])

train_weather = pd.read_csv(os.path.join(DATA_DIR, "train/weather.csv"))
train_weather_blk = weather_block_features(train_weather)

train_trip_log = pd.read_csv(os.path.join(DATA_DIR, "train/trip_log.csv"))
trailing = trailing_trip_counts_train(train_trip_log, feeders["feeder_id"].unique(), train_labels["date"])

# Recent load + voltage features — reusing the exact same cleaned-meter logic
# Task B relies on (same shed/trip/sensor-fault exclusion, same trailing-7-day
# window), so both tasks see a consistent picture of "recent" and neither
# leaks beyond what a real test window provides.
print("\nBuilding recent load + voltage features for Task A (reuses Task B's cleaning logic)...")
clean_meter = load_clean_meter_train(DATA_DIR, feeders)
recent_load, recent_hour_load = trailing_demand_features_train(clean_meter, train_labels, value_col="load")
# How loaded this feeder typically runs in THIS 6-hour block (trailing 7 days):
# overload is the most common recorded trip cause, and it is block-specific.
block_load = (
    recent_hour_load.assign(block=recent_hour_load["hour"] // 6)
    .groupby(["feeder_id", "date", "block"])["recent_same_hour_mean"]
    .agg(block_load_mean="mean", block_load_max="max").reset_index()
)
recent_voltage, _ = trailing_demand_features_train(
    clean_meter, train_labels, value_col="voltage_kv",
    out_names=("recent_mean_voltage", "_unused_same_hour_voltage"),
)
print("Done.")

train_feat = (
    train_labels.merge(feeders, on="feeder_id", how="left")
    .merge(calendar, on="date", how="left")
    .merge(train_weather_blk, on=["date", "block"], how="left")
    .merge(trailing, on=["feeder_id", "date"], how="left")
    .merge(recent_load, on=["feeder_id", "date"], how="left")
    .merge(recent_voltage, on=["feeder_id", "date"], how="left")
)
train_feat["is_holiday"] = train_feat["is_holiday"].fillna(0)
train_feat["ramadan"] = train_feat["ramadan"].fillna(0)
train_feat["trips_recent"] = train_feat["trips_recent"].fillna(0)
train_feat["recent_mean_load"] = train_feat["recent_mean_load"].fillna(
    train_feat.groupby("feeder_id")["recent_mean_load"].transform("mean")
)
train_feat["recent_mean_voltage"] = train_feat["recent_mean_voltage"].fillna(
    train_feat.groupby("feeder_id")["recent_mean_voltage"].transform("mean")
)
train_feat["loading_ratio"] = train_feat["recent_mean_load"] / train_feat["capacity_mw"]

# Station-level trailing trip rate — a feeder's risk is correlated with how
# much trouble its whole grid station has been having lately (shared
# transformers/weather/load conditions), not just its own history. Built
# from the already leakage-safe per-feeder trips_recent, so aggregating it
# introduces no new leakage.
station_trailing = (
    train_feat.groupby(["grid_station", "date"])["trips_recent"].mean()
    .rename("station_trips_recent").reset_index()
)
train_feat = train_feat.merge(station_trailing, on=["grid_station", "date"], how="left")

# Weather-extreme interaction — heat and wind together stress old
# transformers more than either alone.
train_feat["heat_wind_interaction"] = train_feat["temp_max"] * train_feat["wind_max"]
train_feat = train_feat.merge(block_load, on=["feeder_id", "date", "block"], how="left")
for c in ("block_load_mean", "block_load_max"):
    train_feat[c] = train_feat[c].fillna(train_feat["recent_mean_load"])
train_feat["block_loading_ratio"] = train_feat["block_load_max"] / train_feat["capacity_mw"]

print("Train feature table shape:", train_feat.shape)
print("Missing values:\n", train_feat.isna().sum()[train_feat.isna().sum() > 0])

FEATURE_COLS = [
    "block", "complaints_24h", "trips_recent", "station_trips_recent",
    "feeder_id", "grid_station", "category", "critical", "capacity_mw", "transformer_age_years",
    "loss_band", "priority_weight", "is_holiday", "ramadan",
    "temp_mean", "temp_max", "humidity_mean", "wind_mean", "wind_max", "rain_sum", "cloud_mean",
    "heat_wind_interaction",
    "recent_mean_load", "recent_mean_voltage", "loading_ratio",
    "block_load_mean", "block_load_max", "block_loading_ratio",
]
NUMERIC = [
    "complaints_24h", "trips_recent", "station_trips_recent", "capacity_mw", "transformer_age_years",
    "priority_weight", "is_holiday", "ramadan", "temp_mean", "temp_max", "humidity_mean", "wind_mean",
    "wind_max", "rain_sum", "cloud_mean", "heat_wind_interaction",
    "recent_mean_load", "recent_mean_voltage", "loading_ratio",
    "block_load_mean", "block_load_max", "block_loading_ratio",
]
CATEGORICAL = ["block", "feeder_id", "grid_station", "category", "critical", "loss_band"]

# ---------------------------------------------------------------------------
# 2. TIME-BASED TRAIN / VALIDATION SPLIT — never shuffle a time series
# ---------------------------------------------------------------------------
cutoff = train_feat["date"].max() - pd.Timedelta(days=60)
is_val = train_feat["date"] > cutoff

X = train_feat[FEATURE_COLS]
y = train_feat["trip"]

X_train, X_val = X[~is_val], X[is_val]
y_train, y_val = y[~is_val], y[is_val]
print(f"\nTrain: {len(X_train)} (up to {cutoff.date()})  Validation: {len(X_val)} (after)")
print(f"Validation trip rate: {y_val.mean():.3f}")

# ---------------------------------------------------------------------------
# 3. PREPROCESSING + MODEL COMPARISON (same discipline as the practice templates)
# ---------------------------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        (
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            CATEGORICAL,
        ),
    ]
)

rf = Pipeline([("prep", preprocessor), ("clf", RandomForestClassifier(random_state=42, class_weight="balanced"))])
rf_grid = {"clf__n_estimators": [200, 300], "clf__max_depth": [8, 12], "clf__min_samples_leaf": [2, 5]}
rf_search = GridSearchCV(rf, rf_grid, cv=3, scoring="roc_auc", n_jobs=-1)
rf_search.fit(X_train, y_train)

hgb = Pipeline([("prep", preprocessor), ("clf", HistGradientBoostingClassifier(random_state=42, class_weight="balanced"))])
hgb_grid = {"clf__max_depth": [None, 8], "clf__learning_rate": [0.05, 0.1], "clf__max_iter": [150, 250]}
hgb_search = GridSearchCV(hgb, hgb_grid, cv=3, scoring="roc_auc", n_jobs=-1)
hgb_search.fit(X_train, y_train)

ensemble = VotingClassifier(
    estimators=[("rf", rf_search.best_estimator_), ("hgb", hgb_search.best_estimator_)], voting="soft"
)
ensemble_cv = cross_val_score(ensemble, X_train, y_train, cv=3, scoring="roc_auc", n_jobs=-1).mean()
ensemble.fit(X_train, y_train)

candidates = [
    ("Random Forest", rf_search.best_score_, rf_search.best_estimator_),
    ("Gradient Boosting", hgb_search.best_score_, hgb_search.best_estimator_),
    ("Ensemble (RF + GB)", ensemble_cv, ensemble),
]
candidates.sort(key=lambda c: c[1], reverse=True)
winner_name, winner_cv, winner_model_raw = candidates[0]
print("\nModel comparison (3-fold CV ROC-AUC, train-period only):")
for name, score, _ in candidates:
    print(f"  {name}: {score:.3f}")

# Tried isotonic calibration here; reverted — on this dataset size/imbalance
# it skewed the cut-off-based flagging rate (predicted trip rate ~21% vs a
# true ~8%) without improving AUC or F1, so raw probabilities are used as-is.
winner_model = winner_model_raw

# ---------------------------------------------------------------------------
# 4. VALIDATE ON THE HELD-OUT TIME SLICE
# ---------------------------------------------------------------------------
val_proba = winner_model.predict_proba(X_val)[:, 1]
val_auc = roc_auc_score(y_val, val_proba)
print(f"\n{winner_name} validation ROC-AUC (last 60 days, unseen at train time): {val_auc:.3f}")

# Pick the F1-maximizing cut-off on VALIDATION only — this is our one and only
# look at a threshold choice; the real test score is never used for this.
thresholds = np.linspace(0.05, 0.95, 37)
f1s = [f1_score(y_val, (val_proba >= t).astype(int)) for t in thresholds]
best_threshold = float(thresholds[int(np.argmax(f1s))])
best_val_f1 = float(max(f1s))
print(f"Chosen cut-off: {best_threshold:.2f} (validation F1 {best_val_f1:.3f})")

# ---------------------------------------------------------------------------
# 5. EXPLAINABILITY
# ---------------------------------------------------------------------------
perm = permutation_importance(winner_model, X_val, y_val, scoring="roc_auc", n_repeats=3, random_state=42, n_jobs=-1)
top_idx = perm.importances_mean.argsort()[::-1][:8]
top_features = [FEATURE_COLS[i] for i in top_idx]
print("Top features:", top_features)

# ---------------------------------------------------------------------------
# 6. REFIT ON ALL TRAINING DATA for the actual submission model — standard
# practice once validation has confirmed the methodology: no reason to hold
# data back from the model that will actually generate graded predictions.
# ---------------------------------------------------------------------------
final_model = clone(winner_model_raw)
final_model.fit(X, y)

# ---------------------------------------------------------------------------
# 7. BUILD FEATURES FOR THE REAL TEST ROWS + PREDICT
# ---------------------------------------------------------------------------
test_rows = pd.read_csv(os.path.join(DATA_DIR, "test/task_a_rows.csv"))
test_rows["date"] = pd.to_datetime(test_rows["date"])

test_weather = pd.read_csv(os.path.join(DATA_DIR, "test/weather.csv"))
test_weather_blk = weather_block_features(test_weather)

test_trip_log = pd.read_csv(os.path.join(DATA_DIR, "test/trip_log.csv"))
test_trailing = trips_in_window(test_trip_log, ["window_id", "feeder_id"])

test_clean_meter = load_clean_meter_test_window(DATA_DIR, feeders)
test_recent_load = (
    test_clean_meter.groupby(["window_id", "feeder_id"])["load"].mean().rename("recent_mean_load").reset_index()
)
test_recent_voltage = (
    test_clean_meter.groupby(["window_id", "feeder_id"])["voltage_kv"].mean()
    .rename("recent_mean_voltage").reset_index()
)

test_feat = (
    test_rows.merge(feeders, on="feeder_id", how="left")
    .merge(calendar, on="date", how="left")
    .merge(test_weather_blk, on=["date", "block"], how="left")
    .merge(test_trailing, on=["window_id", "feeder_id"], how="left")
    .merge(test_recent_load, on=["window_id", "feeder_id"], how="left")
    .merge(test_recent_voltage, on=["window_id", "feeder_id"], how="left")
)
test_feat["is_holiday"] = test_feat["is_holiday"].fillna(0)
test_feat["ramadan"] = test_feat["ramadan"].fillna(0)
test_feat["trips_recent"] = test_feat["trips_recent"].fillna(0)
test_feat["recent_mean_load"] = test_feat["recent_mean_load"].fillna(
    test_feat.groupby("feeder_id")["recent_mean_load"].transform("mean")
)
test_feat["recent_mean_voltage"] = test_feat["recent_mean_voltage"].fillna(
    test_feat.groupby("feeder_id")["recent_mean_voltage"].transform("mean")
)
test_feat["loading_ratio"] = test_feat["recent_mean_load"] / test_feat["capacity_mw"]

test_station_trailing = (
    test_feat.groupby(["grid_station", "date"])["trips_recent"].mean()
    .rename("station_trips_recent").reset_index()
)
test_feat = test_feat.merge(test_station_trailing, on=["grid_station", "date"], how="left")
test_feat["heat_wind_interaction"] = test_feat["temp_max"] * test_feat["wind_max"]
test_hour_load = (
    test_clean_meter.assign(hour=test_clean_meter["ts"].dt.hour)
    .groupby(["window_id", "feeder_id", "hour"])["load"].mean().rename("recent_same_hour_mean").reset_index()
)
test_block_load = (
    test_hour_load.assign(block=test_hour_load["hour"] // 6)
    .groupby(["window_id", "feeder_id", "block"])["recent_same_hour_mean"]
    .agg(block_load_mean="mean", block_load_max="max").reset_index()
)
test_feat = test_feat.merge(test_block_load, on=["window_id", "feeder_id", "block"], how="left")
for c in ("block_load_mean", "block_load_max"):
    test_feat[c] = test_feat[c].fillna(test_feat["recent_mean_load"])
test_feat["block_loading_ratio"] = test_feat["block_load_max"] / test_feat["capacity_mw"]

missing = test_feat[FEATURE_COLS].isna().sum()
if missing.sum() > 0:
    print("\nWARNING — missing values in test features:\n", missing[missing > 0])

X_test = test_feat[FEATURE_COLS]
test_proba = final_model.predict_proba(X_test)[:, 1]
test_flag = (test_proba >= best_threshold).astype(int)

submission = pd.DataFrame({
    "row_id": test_rows["row_id"],
    "trip_prob": test_proba,
    "trip_flag": test_flag,
})
os.makedirs("submissions", exist_ok=True)
submission.to_csv("submissions/submission_a.csv", index=False)
print(f"\nWrote submissions/submission_a.csv  shape={submission.shape}  predicted trip rate={test_flag.mean():.3f}")

joblib.dump(final_model, os.path.join(MODEL_OUT_DIR, "model.joblib"))
with open(os.path.join(MODEL_OUT_DIR, "threshold.txt"), "w") as f:
    f.write(str(best_threshold))
print(f"Saved model + threshold to {MODEL_OUT_DIR}/")
