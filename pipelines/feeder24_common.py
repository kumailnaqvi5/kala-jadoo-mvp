"""
Shared loading/feature helpers for the FEEDER-24 problem (Tasks A, B, C).
Keeping date-parsing and join logic in one place avoids the same subtle bug
(e.g. DD/MM/YYYY vs YYYY-MM-DD) happening twice in two different scripts.
"""

import os

import numpy as np
import pandas as pd

DATA_DIR = "data/FEEDER-24"


def load_feeders():
    df = pd.read_csv(os.path.join(DATA_DIR, "feeders.csv"))
    df["commissioned"] = pd.to_datetime(df["commissioned"])
    return df


def load_calendar():
    df = pd.read_csv(os.path.join(DATA_DIR, "calendar.csv"))
    df["date"] = pd.to_datetime(df["date"])
    return df


def _block_of_hour(hour):
    return hour // 6


def weather_block_features(weather_df, ts_col="ts_local"):
    """Aggregate hourly weather into one row per (date, block) — used by Task A."""
    w = weather_df.copy()
    w[ts_col] = pd.to_datetime(w[ts_col])
    w["date"] = w[ts_col].dt.normalize()
    w["block"] = w[ts_col].dt.hour // 6
    agg = w.groupby(["date", "block"]).agg(
        temp_mean=("temp_c", "mean"),
        temp_max=("temp_c", "max"),
        humidity_mean=("humidity", "mean"),
        wind_mean=("wind_kmh", "mean"),
        wind_max=("wind_kmh", "max"),
        rain_sum=("rain_mm", "sum"),
        cloud_mean=("cloud_pct", "mean"),
    ).reset_index()
    return agg


def weather_hour_features(weather_df, ts_col="ts_local"):
    """One row per (date, hour) — used by Task B."""
    w = weather_df.copy()
    w[ts_col] = pd.to_datetime(w[ts_col])
    w["date"] = w[ts_col].dt.normalize()
    w["hour"] = w[ts_col].dt.hour
    cols = ["date", "hour", "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]
    return w[cols].drop_duplicates(subset=["date", "hour"])


def trips_in_window(trip_log_df, group_cols, feeder_col="feeder_id"):
    """Count of trips per feeder (optionally per window_id) — used as a trailing
    trip-history feature. Train and test trip_log files are both already scoped
    to "history available as of the prediction point" (train: handled by the
    caller's date-rolling logic; test: the file only contains the 7-day window
    history), so a plain count here never looks into the future."""
    return trip_log_df.groupby(group_cols).size().rename("trips_recent").reset_index()


def trailing_trip_counts_train(trip_log_df, feeders, dates, window_days=7):
    """For TRAIN only: for every (feeder, date) pair, count trips strictly in the
    `window_days` before `date` (never including `date` itself) — the train
    trip_log spans the whole continuous history, so this needs an explicit
    rolling window to avoid leaking same-day or future trips into the feature."""
    tl = trip_log_df.copy()
    tl["trip_date"] = pd.to_datetime(tl["trip_time"]).dt.normalize()
    daily = tl.groupby(["feeder_id", "trip_date"]).size().rename("n").reset_index()

    all_dates = pd.to_datetime(sorted(dates.unique()))
    out = []
    for feeder in feeders:
        s = daily[daily.feeder_id == feeder].set_index("trip_date")["n"]
        s = s.reindex(all_dates, fill_value=0)
        rolling = s.shift(1).rolling(window_days, min_periods=1).sum()
        out.append(pd.DataFrame({"feeder_id": feeder, "date": all_dates, "trips_recent": rolling.values}))
    return pd.concat(out, ignore_index=True)


def shed_or_tripped_hours(shedding_log_df, trip_log_df, date_format=None):
    """Build a set of (feeder_id, hour_timestamp) pairs that were NOT fully
    energised — used to exclude censored meter readings from Task B's
    training labels. Covers both scheduled shedding and unplanned trips, plus
    the single hour right after a shed/trip ends (the 'pick-up surge' hour
    mentioned in the problem statement, whose reading is inflated, not a
    clean demand reading either)."""
    bad = set()

    sl = shedding_log_df.copy()
    sl["start"] = pd.to_datetime(sl["date"], format=date_format, dayfirst=True) + pd.to_timedelta(
        sl["start_time"] + ":00"
    )
    sl["end"] = pd.to_datetime(sl["date"], format=date_format, dayfirst=True) + pd.to_timedelta(
        sl["end_time"] + ":00"
    )
    for _, row in sl.iterrows():
        hour = row["start"].floor("h")
        end = row["end"]
        while hour < end:
            bad.add((row["feeder_id"], hour))
            hour += pd.Timedelta(hours=1)
        bad.add((row["feeder_id"], hour))  # pick-up hour right after

    tl = trip_log_df.copy()
    tl["start"] = pd.to_datetime(tl["trip_time"]).dt.floor("h")
    tl["end"] = pd.to_datetime(tl["restored_time"])
    for _, row in tl.iterrows():
        hour = row["start"]
        end = row["end"] if pd.notna(row["end"]) else hour
        while hour < end:
            bad.add((row["feeder_id"], hour))
            hour += pd.Timedelta(hours=1)
        bad.add((row["feeder_id"], hour))

    return bad
