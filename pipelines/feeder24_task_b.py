"""
FEEDER-24 — Task B: hourly demand forecast (regression).

"Demand" = what the feeder would draw if switched on the whole hour. The
meter only records what actually flowed, so any hour that was shed or
tripped (or the pick-up hour right after) under-/over-states true demand and
must be EXCLUDED from the training label, not just used as-is.

~450k candidate training rows: deliberately skipping exhaustive grid search
here (would multiply runtime many times over for little benefit at this data
volume) in favour of one well-reasoned set of hyperparameters per model,
compared on a clean time-based holdout (k-fold CV would shuffle time order,
which is wrong for a time series regardless of speed).
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feeder24_common import load_calendar, load_feeders, shed_or_tripped_hours, weather_hour_features

DATA_DIR = "data/FEEDER-24"
MODEL_OUT_DIR = "models/feeder24_task_b"
os.makedirs(MODEL_OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. LOAD + CLEAN TRAINING LABELS
# ---------------------------------------------------------------------------
feeders = load_feeders()
calendar = load_calendar()

meter = pd.read_csv(os.path.join(DATA_DIR, "train/meter_readings.csv"))
meter["ts"] = pd.to_datetime(meter["ts"]).dt.floor("h")

# Meters get replaced/reconfigured and links drop (per the problem statement) —
# some readings are obvious sensor-fault spikes (e.g. 11,122 MW on a feeder
# rated for ~9 MW). Exclude anything more than 2x a feeder's rated capacity
# before it ever reaches the model; left in, a handful of these wrecked the
# regression entirely (validation R2 was -456,925 before this fix).
meter = meter.merge(feeders[["feeder_id", "capacity_mw"]], on="feeder_id", how="left")
sensor_fault = meter["load"] > 2 * meter["capacity_mw"]
print(f"Excluding {sensor_fault.sum()} ({sensor_fault.mean():.1%}) sensor-fault readings (load > 2x rated capacity).")
meter = meter[~sensor_fault].drop(columns=["capacity_mw"])

shedding_log = pd.read_csv(os.path.join(DATA_DIR, "train/shedding_log.csv"))
trip_log = pd.read_csv(os.path.join(DATA_DIR, "train/trip_log.csv"))
bad_hours = shed_or_tripped_hours(shedding_log, trip_log)
print(f"Excluding {len(bad_hours)} (feeder, hour) pairs as shed/tripped/pick-up — not clean demand readings.")

meter["is_bad"] = meter.apply(lambda r: (r["feeder_id"], r["ts"]) in bad_hours, axis=1)
clean = meter[~meter["is_bad"]].copy()
print(f"Meter rows: {len(meter)} total, {len(clean)} clean ({len(clean) / len(meter):.1%}) used as demand labels.")

clean["date"] = clean["ts"].dt.normalize()
clean["hour"] = clean["ts"].dt.hour
clean["day_of_week"] = clean["ts"].dt.dayofweek

train_weather_hr = weather_hour_features(pd.read_csv(os.path.join(DATA_DIR, "train/weather.csv")))

train_feat = (
    clean.merge(feeders, on="feeder_id", how="left")
    .merge(calendar, on="date", how="left")
    .merge(train_weather_hr, on=["date", "hour"], how="left")
)
train_feat["is_holiday"] = train_feat["is_holiday"].fillna(0)
train_feat["ramadan"] = train_feat["ramadan"].fillna(0)

print("Train feature table shape:", train_feat.shape)
print("Missing values:\n", train_feat.isna().sum()[train_feat.isna().sum() > 0])
train_feat = train_feat.dropna(subset=["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"])
print("After dropping rows with no matching weather:", train_feat.shape)

FEATURE_COLS = [
    "feeder_id", "hour", "day_of_week", "is_holiday", "ramadan",
    "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct",
    "grid_station", "category", "critical", "capacity_mw", "transformer_age_years",
    "loss_band", "priority_weight",
]
NUMERIC = [
    "hour", "day_of_week", "is_holiday", "ramadan", "temp_c", "humidity", "wind_kmh", "rain_mm",
    "cloud_pct", "capacity_mw", "transformer_age_years", "priority_weight",
]
CATEGORICAL = ["feeder_id", "grid_station", "category", "critical", "loss_band"]

X = train_feat[FEATURE_COLS]
y = train_feat["load"]

# ---------------------------------------------------------------------------
# 2. TIME-BASED TRAIN / VALIDATION SPLIT
# ---------------------------------------------------------------------------
cutoff = train_feat["date"].max() - pd.Timedelta(days=60)
is_val = train_feat["date"] > cutoff
X_train, X_val = X[~is_val], X[is_val]
y_train, y_val = y[~is_val], y[is_val]
print(f"\nTrain: {len(X_train)} (up to {cutoff.date()})  Validation: {len(X_val)} (after)")

# ---------------------------------------------------------------------------
# 3. PREPROCESSING + MODEL COMPARISON (single fit each, no grid search — see
# module docstring for why)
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

rf = Pipeline([("prep", preprocessor), ("reg", RandomForestRegressor(
    n_estimators=200, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1
))])
rf.fit(X_train, y_train)

hgb = Pipeline([("prep", preprocessor), ("reg", HistGradientBoostingRegressor(
    max_depth=10, learning_rate=0.08, max_iter=250, random_state=42
))])
hgb.fit(X_train, y_train)

ensemble = VotingRegressor(estimators=[("rf", rf), ("hgb", hgb)])
ensemble.fit(X_train, y_train)

candidates = []
for name, model in [("Random Forest", rf), ("Gradient Boosting", hgb), ("Ensemble (RF + GB)", ensemble)]:
    pred = model.predict(X_val)
    r2 = r2_score(y_val, pred)
    rmse = np.sqrt(mean_squared_error(y_val, pred))
    candidates.append((name, r2, rmse, model))
    print(f"  {name}: validation R2={r2:.3f}  RMSE={rmse:.3f} MW")

candidates.sort(key=lambda c: c[1], reverse=True)
winner_name, winner_r2, winner_rmse, winner_model = candidates[0]
print(f"\nWinner: {winner_name} (validation R2={winner_r2:.3f}, RMSE={winner_rmse:.3f} MW)")

# ---------------------------------------------------------------------------
# 4. EXPLAINABILITY
# ---------------------------------------------------------------------------
perm = permutation_importance(winner_model, X_val, y_val, scoring="r2", n_repeats=3, random_state=42, n_jobs=1)
top_idx = perm.importances_mean.argsort()[::-1][:8]
top_features = [FEATURE_COLS[i] for i in top_idx]
print("Top features:", top_features)

# ---------------------------------------------------------------------------
# 5. REFIT ON ALL CLEAN TRAINING DATA for the submission model
# ---------------------------------------------------------------------------
winner_name_for_refit = candidates[0][0]
if winner_name_for_refit == "Random Forest":
    final_model = Pipeline([("prep", preprocessor), ("reg", RandomForestRegressor(
        n_estimators=200, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1
    ))])
elif winner_name_for_refit == "Gradient Boosting":
    final_model = Pipeline([("prep", preprocessor), ("reg", HistGradientBoostingRegressor(
        max_depth=10, learning_rate=0.08, max_iter=250, random_state=42
    ))])
else:
    rf_full = Pipeline([("prep", preprocessor), ("reg", RandomForestRegressor(
        n_estimators=200, max_depth=14, min_samples_leaf=3, random_state=42, n_jobs=-1
    ))])
    hgb_full = Pipeline([("prep", preprocessor), ("reg", HistGradientBoostingRegressor(
        max_depth=10, learning_rate=0.08, max_iter=250, random_state=42
    ))])
    final_model = VotingRegressor(estimators=[("rf", rf_full), ("hgb", hgb_full)])
final_model.fit(X, y)

# ---------------------------------------------------------------------------
# 6. BUILD FEATURES FOR THE REAL TEST ROWS + PREDICT
# ---------------------------------------------------------------------------
test_rows = pd.read_csv(os.path.join(DATA_DIR, "test/task_b_rows.csv"))
test_rows["date"] = pd.to_datetime(test_rows["date"])
test_rows["day_of_week"] = test_rows["date"].dt.dayofweek

test_weather_hr = weather_hour_features(pd.read_csv(os.path.join(DATA_DIR, "test/weather.csv")))

test_feat = (
    test_rows.merge(feeders, on="feeder_id", how="left")
    .merge(calendar, on="date", how="left")
    .merge(test_weather_hr, on=["date", "hour"], how="left")
)
test_feat["is_holiday"] = test_feat["is_holiday"].fillna(0)
test_feat["ramadan"] = test_feat["ramadan"].fillna(0)

missing = test_feat[FEATURE_COLS].isna().sum()
if missing.sum() > 0:
    print("\nWARNING — missing values in test features:\n", missing[missing > 0])

X_test = test_feat[FEATURE_COLS]
test_pred = final_model.predict(X_test)
test_pred = np.clip(test_pred, 0, None)  # demand can't be negative

submission = pd.DataFrame({"row_id": test_rows["row_id"], "demand_mw": test_pred})
os.makedirs("submissions", exist_ok=True)
submission.to_csv("submissions/submission_b.csv", index=False)
print(f"\nWrote submissions/submission_b.csv  shape={submission.shape}  mean demand={test_pred.mean():.2f} MW")

joblib.dump(final_model, os.path.join(MODEL_OUT_DIR, "model.joblib"))
print(f"Saved model to {MODEL_OUT_DIR}/")

# Save the per-(feeder,date,hour) demand forecast separately too — Task C needs
# this exact table (not just the submission file) to build the shedding plan.
test_feat[["row_id", "window_id", "feeder_id", "date", "hour"]].assign(demand_mw=test_pred).to_csv(
    os.path.join(MODEL_OUT_DIR, "test_demand_forecast.csv"), index=False
)
