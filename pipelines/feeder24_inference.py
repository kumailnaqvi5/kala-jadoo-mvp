"""
FEEDER-24 — inference-only pipeline for the MVP app.

Loads the already-trained artifacts saved by feeder24_task_a.py / _b.py
(model.joblib, threshold.txt, safety_margin_mw.txt) and runs them on a new
test-shaped data folder. Never retrains, never hand-edits a prediction —
mirrors the test-feature-building logic in those two scripts exactly (same
cleaning, same lag features, same joins), so a prediction made here is built
the identical, leakage-safe way as the one in submissions/.

A "test-shaped folder" means one containing, directly inside it:
  task_a_rows.csv, task_b_rows.csv, meter_readings.csv, weather.csv,
  trip_log.csv, shedding_log.csv, station_supply.csv
(the same shape as data/FEEDER-24/test/). feeders.csv / calendar.csv are
treated as fixed grid/calendar reference data: used from the new folder if
present there, otherwise from the bundled competition dataset.
"""

import os

import joblib
import numpy as np
import pandas as pd

from feeder24_common import (
    add_same_hour_lags,
    build_shedding_plan,
    clean_meter_readings,
    shed_or_tripped_hours,
    trips_in_window,
    weather_block_features,
    weather_hour_features,
)

BUNDLED_DATA_DIR = "data/FEEDER-24"
MODEL_A_DIR = "models/feeder24_task_a"
MODEL_B_DIR = "models/feeder24_task_b"

REQUIRED_TEST_FILES = [
    "task_a_rows.csv", "task_b_rows.csv", "meter_readings.csv",
    "weather.csv", "trip_log.csv", "shedding_log.csv", "station_supply.csv",
]

TASK_A_FEATURE_COLS = [
    "block", "complaints_24h", "trips_recent", "station_trips_recent",
    "feeder_id", "grid_station", "category", "critical", "capacity_mw", "transformer_age_years",
    "loss_band", "priority_weight", "is_holiday", "ramadan",
    "temp_mean", "temp_max", "humidity_mean", "wind_mean", "wind_max", "rain_sum", "cloud_mean",
    "heat_wind_interaction",
    "recent_mean_load", "recent_mean_voltage", "loading_ratio",
    "block_load_mean", "block_load_max", "block_loading_ratio",
]
TASK_B_FEATURE_COLS = [
    "feeder_id", "hour", "day_of_week", "is_holiday", "ramadan",
    "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct",
    "grid_station", "category", "critical", "capacity_mw", "transformer_age_years",
    "loss_band", "priority_weight", "recent_mean_load", "recent_same_hour_mean",
    "lag_1d_same_hour", "lag_7d_same_hour",
]


def check_data_folder(data_dir):
    """List of required files missing from data_dir — empty means it's usable."""
    if not data_dir or not os.path.isdir(data_dir):
        return REQUIRED_TEST_FILES
    return [f for f in REQUIRED_TEST_FILES if not os.path.exists(os.path.join(data_dir, f))]


def _load_reference(data_dir):
    """feeders.csv / calendar.csv: the new folder's own copy if it has one,
    else the bundled FEEDER-24 reference files (grid topology and calendar
    don't change per test window)."""
    feeders_path = os.path.join(data_dir, "feeders.csv")
    if not os.path.exists(feeders_path):
        feeders_path = os.path.join(BUNDLED_DATA_DIR, "feeders.csv")
    calendar_path = os.path.join(data_dir, "calendar.csv")
    if not os.path.exists(calendar_path):
        calendar_path = os.path.join(BUNDLED_DATA_DIR, "calendar.csv")

    feeders = pd.read_csv(feeders_path)
    feeders["commissioned"] = pd.to_datetime(feeders["commissioned"])
    calendar = pd.read_csv(calendar_path)
    calendar["date"] = pd.to_datetime(calendar["date"])
    return feeders, calendar


def _clean_meter_window(data_dir, feeders):
    """Same cleaning as feeder24_common.load_clean_meter_test_window (UTC+5
    fix, sensor-fault filter, shed/trip/pick-up exclusion), reading straight
    from data_dir instead of always data/FEEDER-24/test."""
    meter = pd.read_csv(os.path.join(data_dir, "meter_readings.csv"))
    meter["ts"] = (pd.to_datetime(meter["ts"]) + pd.Timedelta(hours=5)).dt.floor("h")
    meter = meter.merge(feeders[["feeder_id", "capacity_mw"]], on="feeder_id", how="left")
    meter = meter[meter["load"] <= 2 * meter["capacity_mw"]].drop(columns=["capacity_mw"])

    shedding_log = pd.read_csv(os.path.join(data_dir, "shedding_log.csv"))
    trip_log = pd.read_csv(os.path.join(data_dir, "trip_log.csv"))
    bad_hours = set()
    for window_id, grp in shedding_log.groupby("window_id"):
        for feeder, hour in shed_or_tripped_hours(grp, trip_log[trip_log.window_id == window_id]):
            bad_hours.add((window_id, feeder, hour))
    return clean_meter_readings(meter, feeders, bad_hours, ["window_id", "feeder_id", "ts"])


def run_task_a(data_dir):
    """Trip-risk predictions for every row in <data_dir>/task_a_rows.csv.
    Returns (submission, detail) — submission matches submission_a.csv's
    schema; detail adds grid_station/date/block for the app's display."""
    feeders, calendar = _load_reference(data_dir)

    test_rows = pd.read_csv(os.path.join(data_dir, "task_a_rows.csv"))
    test_rows["date"] = pd.to_datetime(test_rows["date"])

    weather_blk = weather_block_features(pd.read_csv(os.path.join(data_dir, "weather.csv")))
    trip_log = pd.read_csv(os.path.join(data_dir, "trip_log.csv"))
    trailing = trips_in_window(trip_log, ["window_id", "feeder_id"])

    clean_meter = _clean_meter_window(data_dir, feeders)
    recent_load = (
        clean_meter.groupby(["window_id", "feeder_id"])["load"].mean().rename("recent_mean_load").reset_index()
    )
    recent_voltage = (
        clean_meter.groupby(["window_id", "feeder_id"])["voltage_kv"].mean()
        .rename("recent_mean_voltage").reset_index()
    )

    feat = (
        test_rows.merge(feeders, on="feeder_id", how="left")
        .merge(calendar, on="date", how="left")
        .merge(weather_blk, on=["date", "block"], how="left")
        .merge(trailing, on=["window_id", "feeder_id"], how="left")
        .merge(recent_load, on=["window_id", "feeder_id"], how="left")
        .merge(recent_voltage, on=["window_id", "feeder_id"], how="left")
    )
    feat["is_holiday"] = feat["is_holiday"].fillna(0)
    feat["ramadan"] = feat["ramadan"].fillna(0)
    feat["trips_recent"] = feat["trips_recent"].fillna(0)
    feat["recent_mean_load"] = feat["recent_mean_load"].fillna(
        feat.groupby("feeder_id")["recent_mean_load"].transform("mean")
    )
    feat["recent_mean_voltage"] = feat["recent_mean_voltage"].fillna(
        feat.groupby("feeder_id")["recent_mean_voltage"].transform("mean")
    )
    feat["loading_ratio"] = feat["recent_mean_load"] / feat["capacity_mw"]
    station_trailing = (
        feat.groupby(["grid_station", "date"])["trips_recent"].mean()
        .rename("station_trips_recent").reset_index()
    )
    feat = feat.merge(station_trailing, on=["grid_station", "date"], how="left")
    feat["heat_wind_interaction"] = feat["temp_max"] * feat["wind_max"]
    hour_load = (
        clean_meter.assign(hour=clean_meter["ts"].dt.hour)
        .groupby(["window_id", "feeder_id", "hour"])["load"].mean().rename("recent_same_hour_mean").reset_index()
    )
    block_load = (
        hour_load.assign(block=hour_load["hour"] // 6)
        .groupby(["window_id", "feeder_id", "block"])["recent_same_hour_mean"]
        .agg(block_load_mean="mean", block_load_max="max").reset_index()
    )
    feat = feat.merge(block_load, on=["window_id", "feeder_id", "block"], how="left")
    for c in ("block_load_mean", "block_load_max"):
        feat[c] = feat[c].fillna(feat["recent_mean_load"])
    feat["block_loading_ratio"] = feat["block_load_max"] / feat["capacity_mw"]

    model = joblib.load(os.path.join(MODEL_A_DIR, "model.joblib"))
    with open(os.path.join(MODEL_A_DIR, "threshold.txt")) as f:
        threshold = float(f.read().strip())

    X = feat[TASK_A_FEATURE_COLS]
    proba = model.predict_proba(X)[:, 1]
    flag = (proba >= threshold).astype(int)

    submission = pd.DataFrame({"row_id": test_rows["row_id"], "trip_prob": proba, "trip_flag": flag})
    detail = feat[["row_id", "window_id", "feeder_id", "grid_station", "date", "block"]].assign(
        trip_prob=proba, trip_flag=flag
    )
    return submission, detail


def run_task_b(data_dir):
    """Demand forecast for every row in <data_dir>/task_b_rows.csv.
    Returns (submission, detail) — detail keeps window_id/feeder_id/hour,
    which Task C's shedding plan needs."""
    feeders, calendar = _load_reference(data_dir)

    test_rows = pd.read_csv(os.path.join(data_dir, "task_b_rows.csv"))
    test_rows["date"] = pd.to_datetime(test_rows["date"])
    test_rows["day_of_week"] = test_rows["date"].dt.day_of_week

    weather_hr = weather_hour_features(pd.read_csv(os.path.join(data_dir, "weather.csv")))

    test_clean = _clean_meter_window(data_dir, feeders)
    recent_overall = (
        test_clean.groupby(["window_id", "feeder_id"])["load"].mean().rename("recent_mean_load").reset_index()
    )
    recent_hour = (
        test_clean.assign(hour=test_clean["ts"].dt.hour)
        .groupby(["window_id", "feeder_id", "hour"])["load"].mean()
        .rename("recent_same_hour_mean").reset_index()
    )

    feat = (
        test_rows.merge(feeders, on="feeder_id", how="left")
        .merge(calendar, on="date", how="left")
        .merge(weather_hr, on=["date", "hour"], how="left")
        .merge(recent_overall, on=["window_id", "feeder_id"], how="left")
        .merge(recent_hour, on=["window_id", "feeder_id", "hour"], how="left")
    )
    feat["is_holiday"] = feat["is_holiday"].fillna(0)
    feat["ramadan"] = feat["ramadan"].fillna(0)
    fallback = feat.groupby("feeder_id")["capacity_mw"].transform(lambda s: s.iloc[0]) * 0.3
    feat["recent_mean_load"] = feat["recent_mean_load"].fillna(fallback)
    feat["recent_same_hour_mean"] = feat["recent_same_hour_mean"].fillna(feat["recent_mean_load"])
    feat = add_same_hour_lags(feat, test_clean[["window_id", "feeder_id", "ts", "load"]], ["window_id", "feeder_id"])

    model = joblib.load(os.path.join(MODEL_B_DIR, "model.joblib"))
    X = feat[TASK_B_FEATURE_COLS]
    pred = np.clip(model.predict(X), 0, None)  # demand can't be negative

    submission = pd.DataFrame({"row_id": feat["row_id"], "demand_mw": pred})
    detail = feat[["row_id", "window_id", "feeder_id", "grid_station", "date", "hour"]].assign(demand_mw=pred)
    return submission, detail


def run_task_c(data_dir, task_b_detail):
    """Shedding plan built on Task B's just-computed forecast (not re-read
    from disk) plus <data_dir>/station_supply.csv. Returns (submission,
    detail, safety_margin_mw)."""
    feeders, _ = _load_reference(data_dir)
    with open(os.path.join(MODEL_B_DIR, "safety_margin_mw.txt")) as f:
        safety_margin_mw = float(f.read().strip())

    supply = pd.read_csv(os.path.join(data_dir, "station_supply.csv"))
    submission = build_shedding_plan(task_b_detail, supply, feeders, safety_margin_mw, policy="cost_per_mw")
    detail = task_b_detail.merge(submission, on="row_id", how="left")
    # Bring the station's available_mw onto every feeder-row at that
    # (window, station, hour) — lets the app chart total demand against
    # capacity directly, which is the actual reason a shed decision is made.
    detail = detail.merge(
        supply[["window_id", "grid_station", "hour", "available_mw"]],
        on=["window_id", "grid_station", "hour"], how="left",
    )
    return submission, detail, safety_margin_mw
