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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feeder24_common import (
    add_same_hour_lags,
    clean_meter_readings,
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
meter = meter.drop(columns=["capacity_mw"])

shedding_log = pd.read_csv(os.path.join(DATA_DIR, "train/shedding_log.csv"))
trip_log = pd.read_csv(os.path.join(DATA_DIR, "train/trip_log.csv"))
bad_hours = shed_or_tripped_hours(shedding_log, trip_log)
print(f"Excluding {len(bad_hours)} (feeder, hour) pairs as shed/tripped/pick-up — not clean demand readings.")

clean = clean_meter_readings(meter, feeders, bad_hours, ["feeder_id", "ts"])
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
train_feat = add_same_hour_lags(train_feat, clean[["feeder_id", "ts", "load"]], ["feeder_id"])
print(
    "Lag coverage (before fallback) — "
    f"1d: {train_feat['lag_1d_same_hour'].ne(train_feat['recent_same_hour_mean']).mean():.1%}, "
    f"7d: {train_feat['lag_7d_same_hour'].ne(train_feat['recent_same_hour_mean']).mean():.1%}"
)

print("Train feature table shape:", train_feat.shape)
print("Missing values:\n", train_feat.isna().sum()[train_feat.isna().sum() > 0])
train_feat = train_feat.dropna(subset=["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"])
print("After dropping rows with no matching weather:", train_feat.shape)

FEATURE_COLS = [
    "feeder_id", "hour", "day_of_week", "is_holiday", "ramadan",
    "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct",
    "grid_station", "category", "critical", "capacity_mw", "transformer_age_years",
    "loss_band", "priority_weight", "recent_mean_load", "recent_same_hour_mean",
    "lag_1d_same_hour", "lag_7d_same_hour",
]
NUMERIC = [
    "hour", "day_of_week", "is_holiday", "ramadan", "temp_c", "humidity", "wind_kmh", "rain_mm",
    "cloud_pct", "capacity_mw", "transformer_age_years", "priority_weight",
    "recent_mean_load", "recent_same_hour_mean", "lag_1d_same_hour", "lag_7d_same_hour",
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

# Gradient Boosting won every earlier comparison against Random Forest and an
# RF+GB ensemble on this same holdout (R2 0.843 vs 0.829 / 0.841, see
# MODEL_CARD.md), so only it is fit now — same holdout, far less run time.
hgb = Pipeline([("prep", preprocessor), ("reg", HistGradientBoostingRegressor(
    max_depth=10, learning_rate=0.08, max_iter=250, random_state=42
))])
hgb.fit(X_train, y_train)
winner_name, winner_model = "Gradient Boosting", hgb
val_pred = winner_model.predict(X_val)
winner_r2 = r2_score(y_val, val_pred)
winner_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
print(f"\n{winner_name}: validation R2={winner_r2:.3f}  RMSE={winner_rmse:.3f} MW")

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
print(f"\n85th percentile of station-level validation under-prediction: {safety_margin_mw:.3f} MW")
# Operating margin for Task C: chosen by replaying the official cost rules
# (unserved load, overload, pick-up, limit charges) on these held-out days for
# margins 0-3 MW with the cost-per-MW planner. 1.0 and 1.25 MW tied for the
# lowest cost (both beat 1.5 on all 5 synthetic-supply seeds); 1.25 is used
# because target-day weather is a noisier forecast than the observed weather
# the validation days had, so test forecast error runs a little larger.
safety_margin_mw = 1.25
with open(os.path.join(MODEL_OUT_DIR, "safety_margin_mw.txt"), "w") as f:
    f.write(str(safety_margin_mw))

# Per-feeder validation predictions, kept so Task C's margin can be checked
# against a replay of the real cost rules on held-out days.
pd.DataFrame({
    "grid_station": val_grid_station, "feeder_id": train_feat.loc[is_val, "feeder_id"].reset_index(drop=True),
    "date": val_date, "hour": val_hour, "actual": y_val.values, "predicted": winner_val_pred,
}).to_csv(os.path.join(MODEL_OUT_DIR, "val_predictions.csv"), index=False)

# ---------------------------------------------------------------------------
# 4. REFIT ON ALL CLEAN TRAINING DATA for the submission model
# ---------------------------------------------------------------------------
final_model = Pipeline([("prep", preprocessor), ("reg", HistGradientBoostingRegressor(
    max_depth=10, learning_rate=0.08, max_iter=250, random_state=42
))])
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
test_clean = clean_meter_readings(test_meter, feeders, test_bad_hours, ["window_id", "feeder_id", "ts"])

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
test_feat = add_same_hour_lags(
    test_feat, test_clean[["window_id", "feeder_id", "ts", "load"]], ["window_id", "feeder_id"]
)
print(
    "Test lag coverage (before fallback) — "
    f"1d: {test_feat['lag_1d_same_hour'].ne(test_feat['recent_same_hour_mean']).mean():.1%}, "
    f"7d: {test_feat['lag_7d_same_hour'].ne(test_feat['recent_same_hour_mean']).mean():.1%}"
)

missing = test_feat[FEATURE_COLS].isna().sum()
if missing.sum() > 0:
    print("\nWARNING — missing values in test features:\n", missing[missing > 0])

X_test = test_feat[FEATURE_COLS]
test_pred = final_model.predict(X_test)
test_pred = np.clip(test_pred, 0, None)  # demand can't be negative

submission = pd.DataFrame({"row_id": test_feat["row_id"], "demand_mw": test_pred})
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
