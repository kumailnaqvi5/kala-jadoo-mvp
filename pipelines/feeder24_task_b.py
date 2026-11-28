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

from feeder24_common import (
    load_calendar,
    load_feeders,
    shed_or_tripped_hours,
    trailing_demand_features_train,
    weather_hour_features,
)

DATA_DIR = "data/FEEDER-24"
MODEL_OUT_DIR = "models/feeder24_task_b"
os.makedirs(MODEL_OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. LOAD + CLEAN TRAINING LABELS
# ---------------------------------------------------------------------------
feeders = load_feeders()
calendar = load_calendar()

meter = pd.read_csv(os.path.join(DATA_DIR, "train/meter_readings.csv"))
# The problem statement says meter ts is UTC, while shedding_log/trip_log/
# calendar/weather are all PKT (UTC+5) — verified directly against a real
# trip event (the zero-load window in raw ts sat exactly 5h before the
# trip_log's stated time). Converting here so every downstream join and the
# shed/trip exclusion below compare timestamps in the same clock.
meter["ts"] = (pd.to_datetime(meter["ts"]) + pd.Timedelta(hours=5)).dt.floor("h")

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

# Recent-demand lag features — likely the single strongest predictor of
# demand, but built using ONLY the trailing 7 days before each row's date
# (never the full history), because that's all a real test window ever
# provides. Using more than that here would look great in validation and
# then silently fail (or do nothing) on the real test windows.
print("\nBuilding trailing 7-day demand features (this loops per feeder/date, takes a minute)...")
recent_overall, recent_hour = trailing_demand_features_train(clean[["feeder_id", "ts", "load"]], clean)
print("Done.")

train_weather_hr = weather_hour_features(pd.read_csv(os.path.join(DATA_DIR, "train/weather.csv")))

train_feat = (
    clean.merge(feeders, on="feeder_id", how="left")
    .merge(calendar, on="date", how="left")
    .merge(train_weather_hr, on=["date", "hour"], how="left")
    .merge(recent_overall, on=["feeder_id", "date"], how="left")
    .merge(recent_hour, on=["feeder_id", "date", "hour"], how="left")
)
train_feat["is_holiday"] = train_feat["is_holiday"].fillna(0)
train_feat["ramadan"] = train_feat["ramadan"].fillna(0)
# No 7-day history yet (very start of the training period) — fall back to the
# feeder's overall mean load rather than dropping the row.
fallback = train_feat.groupby("feeder_id")["load"].transform("mean")
train_feat["recent_mean_load"] = train_feat["recent_mean_load"].fillna(fallback)
train_feat["recent_same_hour_mean"] = train_feat["recent_same_hour_mean"].fillna(fallback)

print("Train feature table shape:", train_feat.shape)
print("Missing values:\n", train_feat.isna().sum()[train_feat.isna().sum() > 0])
train_feat = train_feat.dropna(subset=["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"])
print("After dropping rows with no matching weather:", train_feat.shape)

FEATURE_COLS = [
    "feeder_id", "hour", "day_of_week", "is_holiday", "ramadan",
    "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct",
    "grid_station", "category", "critical", "capacity_mw", "transformer_age_years",
    "loss_band", "priority_weight", "recent_mean_load", "recent_same_hour_mean",
]
NUMERIC = [
    "hour", "day_of_week", "is_holiday", "ramadan", "temp_c", "humidity", "wind_kmh", "rain_mm",
    "cloud_pct", "capacity_mw", "transformer_age_years", "priority_weight",
    "recent_mean_load", "recent_same_hour_mean",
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
# 3b. SAFETY MARGIN FOR TASK C — there's no historical station_supply.csv at
# all (verified: train/ has no such file), so a true historical cost-replay
# backtest isn't buildable from the given data. Instead, measure how much we
# actually under-predict on real validation data, and use that (not a guess)
# as the buffer Task C applies to its planning view of demand. Submission B
# itself stays the unbiased point estimate — this margin is for Task C only.
#
# Computed at the STATION-HOUR TOTAL level, not per feeder: individual
# feeders' errors partly cancel (some over-predicted, some under, at any
# given hour) — a per-feeder margin applied to every feeder at a station
# simultaneously assumes they're all at their worst case at once, which
# massively overstates real aggregate risk (first attempt at this nearly
# doubled the shed rate). A station-total margin reflects that cancellation
# directly, since it's measured on the sums, not the individual feeders.
winner_val_pred = winner_model.predict(X_val)
val_grid_station = train_feat.loc[is_val, "grid_station"].reset_index(drop=True)
val_date = train_feat.loc[is_val, "date"].reset_index(drop=True)
val_hour = train_feat.loc[is_val, "hour"].reset_index(drop=True)
station_level = pd.DataFrame({
    "grid_station": val_grid_station, "date": val_date, "hour": val_hour,
    "actual": y_val.values, "predicted": winner_val_pred,
}).groupby(["grid_station", "date", "hour"]).sum(numeric_only=True)
station_residuals = station_level["actual"] - station_level["predicted"]
station_underpredictions = station_residuals[station_residuals > 0]
safety_margin_mw = (
    float(np.percentile(station_underpredictions, 85)) if len(station_underpredictions) > 0 else 0.0
)
print(f"\nSafety margin for Task C (85th percentile of validation under-prediction): {safety_margin_mw:.3f} MW")
with open(os.path.join(MODEL_OUT_DIR, "safety_margin_mw.txt"), "w") as f:
    f.write(str(safety_margin_mw))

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

# Clean test's own 7-day meter history the same way as train (UTC fix, sensor
# faults, shed/trip exclusion) so the recent-demand features are built
# identically on both sides — this is exactly the logic the MVP app needs to
# reuse unchanged on a brand new test folder.
test_meter = pd.read_csv(os.path.join(DATA_DIR, "test/meter_readings.csv"))
test_meter["ts"] = (pd.to_datetime(test_meter["ts"]) + pd.Timedelta(hours=5)).dt.floor("h")
test_meter = test_meter.merge(feeders[["feeder_id", "capacity_mw"]], on="feeder_id", how="left")
test_meter = test_meter[test_meter["load"] <= 2 * test_meter["capacity_mw"]].drop(columns=["capacity_mw"])

test_shedding_log = pd.read_csv(os.path.join(DATA_DIR, "test/shedding_log.csv"))
test_trip_log_hist = pd.read_csv(os.path.join(DATA_DIR, "test/trip_log.csv"))
test_bad_hours = set()
for window_id, grp in test_shedding_log.groupby("window_id"):
    for feeder, hour in shed_or_tripped_hours(grp, test_trip_log_hist[test_trip_log_hist.window_id == window_id]):
        test_bad_hours.add((window_id, feeder, hour))
test_meter["is_bad"] = test_meter.apply(
    lambda r: (r["window_id"], r["feeder_id"], r["ts"]) in test_bad_hours, axis=1
)
test_clean = test_meter[~test_meter["is_bad"]].copy()

# Grouped by window_id (each window's 7-day history is independent of the others)
recent_overall_test_w = test_clean.groupby(["window_id", "feeder_id"])["load"].mean().rename("recent_mean_load").reset_index()
recent_hour_test_w = (
    test_clean.assign(hour=test_clean["ts"].dt.hour)
    .groupby(["window_id", "feeder_id", "hour"])["load"].mean()
    .rename("recent_same_hour_mean").reset_index()
)

test_feat = (
    test_rows.merge(feeders, on="feeder_id", how="left")
    .merge(calendar, on="date", how="left")
    .merge(test_weather_hr, on=["date", "hour"], how="left")
    .merge(recent_overall_test_w, on=["window_id", "feeder_id"], how="left")
    .merge(recent_hour_test_w, on=["window_id", "feeder_id", "hour"], how="left")
)
test_feat["is_holiday"] = test_feat["is_holiday"].fillna(0)
test_feat["ramadan"] = test_feat["ramadan"].fillna(0)
test_fallback = test_feat.groupby("feeder_id")["capacity_mw"].transform(lambda s: s.iloc[0]) * 0.3
test_feat["recent_mean_load"] = test_feat["recent_mean_load"].fillna(test_fallback)
test_feat["recent_same_hour_mean"] = test_feat["recent_same_hour_mean"].fillna(test_feat["recent_mean_load"])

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
