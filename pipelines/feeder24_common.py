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


def recent_demand_lookup(clean_df, max_lag_days=7):
    """Build a per-feeder lookup of recent clean demand, for two features:
    recent_mean_load (that feeder's average load over its last available
    clean hours, any hour) and a per-(feeder,hour) same-hour trailing mean —
    both computable from ONLY a trailing window, so they work identically on
    a 7-day test history as on the full train history (never a feature that
    needs more than what test actually provides).

    `clean_df` must have columns feeder_id, ts (hourly, already in the same
    clock as everything else), load.
    """
    overall = clean_df.groupby("feeder_id")["load"].mean().rename("recent_mean_load")
    by_hour = (
        clean_df.assign(hour=clean_df["ts"].dt.hour)
        .groupby(["feeder_id", "hour"])["load"]
        .mean()
        .rename("recent_same_hour_mean")
    )
    return overall, by_hour


def trailing_demand_features_train(
    clean_df, rows_df, max_lag_days=7, value_col="load",
    out_names=("recent_mean_load", "recent_same_hour_mean"),
):
    """TRAIN only: for every (feeder_id, date, hour) row, compute two trailing
    features over ONLY the `max_lag_days` strictly before that row's date
    (never including the row's own day) — mirrors exactly what a 7-day test
    history window can see, so train and test features are built the same
    way. Generic over `value_col` so the same logic covers both recent demand
    (load) and recent voltage (voltage_kv) without duplicating the loop."""
    clean_df = clean_df.sort_values("ts")
    out_overall = []
    out_hour = []
    unique_dates = pd.to_datetime(sorted(rows_df["date"].unique()))
    for feeder, g in clean_df.groupby("feeder_id"):
        g = g.set_index("ts")
        for d in unique_dates:
            window_start = d - pd.Timedelta(days=max_lag_days)
            win = g.loc[window_start:d - pd.Timedelta(hours=1)]
            if len(win) == 0:
                out_overall.append((feeder, d, np.nan))
                continue
            out_overall.append((feeder, d, win[value_col].mean()))
            for h, grp in win.groupby(win.index.hour):
                out_hour.append((feeder, d, h, grp[value_col].mean()))
    overall_df = pd.DataFrame(out_overall, columns=["feeder_id", "date", out_names[0]])
    hour_df = pd.DataFrame(out_hour, columns=["feeder_id", "date", "hour", out_names[1]])
    return overall_df, hour_df


def load_clean_meter_train(data_dir, feeders):
    """Shared by every task that needs clean (non-shed/tripped/sensor-fault)
    meter history — so the exact same cleaning rules apply everywhere, not a
    slightly-different copy per script."""
    meter = pd.read_csv(os.path.join(data_dir, "train/meter_readings.csv"))
    meter["ts"] = (pd.to_datetime(meter["ts"]) + pd.Timedelta(hours=5)).dt.floor("h")
    meter = meter.merge(feeders[["feeder_id", "capacity_mw"]], on="feeder_id", how="left")
    meter = meter[meter["load"] <= 2 * meter["capacity_mw"]].drop(columns=["capacity_mw"])

    shedding_log = pd.read_csv(os.path.join(data_dir, "train/shedding_log.csv"))
    trip_log = pd.read_csv(os.path.join(data_dir, "train/trip_log.csv"))
    bad_hours = shed_or_tripped_hours(shedding_log, trip_log)
    meter["is_bad"] = meter.apply(lambda r: (r["feeder_id"], r["ts"]) in bad_hours, axis=1)
    return meter[~meter["is_bad"]].copy()


def load_clean_meter_test_window(data_dir, feeders):
    """Test equivalent: cleaned per (window_id, feeder_id, ts), using only
    that window's own 7-day history — same cleaning rules, scoped per window
    since each test window's history is independent of the others."""
    meter = pd.read_csv(os.path.join(data_dir, "test/meter_readings.csv"))
    meter["ts"] = (pd.to_datetime(meter["ts"]) + pd.Timedelta(hours=5)).dt.floor("h")
    meter = meter.merge(feeders[["feeder_id", "capacity_mw"]], on="feeder_id", how="left")
    meter = meter[meter["load"] <= 2 * meter["capacity_mw"]].drop(columns=["capacity_mw"])

    shedding_log = pd.read_csv(os.path.join(data_dir, "test/shedding_log.csv"))
    trip_log = pd.read_csv(os.path.join(data_dir, "test/trip_log.csv"))
    bad_hours = set()
    for window_id, grp in shedding_log.groupby("window_id"):
        for feeder, hour in shed_or_tripped_hours(grp, trip_log[trip_log.window_id == window_id]):
            bad_hours.add((window_id, feeder, hour))
    meter["is_bad"] = meter.apply(lambda r: (r["window_id"], r["feeder_id"], r["ts"]) in bad_hours, axis=1)
    return meter[~meter["is_bad"]].copy()


def build_shedding_plan(
    forecast, supply, feeders, safety_margin_mw,
    surge_factor=0.12, surge_cap_hours=3, daily_limit_hours=6, consecutive_limit_hours=2,
):
    """Shared greedy shedding-plan logic for Task C — used by both the
    training/submission script (feeder24_task_c.py) and the MVP app's
    inference path, so there's exactly one copy of this decision logic.

    `forecast` needs columns: window_id, feeder_id, hour, row_id, demand_mw.
    `supply` needs columns: window_id, grid_station, hour, available_mw.
    `feeders` needs columns: feeder_id, critical, priority_weight, grid_station.
    Returns a DataFrame with columns row_id, shed.
    """
    critical_set = set(feeders.loc[feeders["critical"] == 1, "feeder_id"])
    priority = feeders.set_index("feeder_id")["priority_weight"].to_dict()
    station_of = feeders.set_index("feeder_id")["grid_station"].to_dict()

    decisions = []

    for window_id, win_forecast in forecast.groupby("window_id"):
        win_forecast = win_forecast.sort_values("hour")
        win_supply = supply[supply["window_id"] == window_id].set_index(["grid_station", "hour"])["available_mw"]

        consecutive_off = {f: 0 for f in win_forecast["feeder_id"].unique()}
        daily_off = {f: 0 for f in win_forecast["feeder_id"].unique()}
        row_id_by_feeder_hour = win_forecast.set_index(["feeder_id", "hour"])["row_id"].to_dict()
        demand_by_feeder_hour = win_forecast.set_index(["feeder_id", "hour"])["demand_mw"].to_dict()

        shed_this_window = {}

        for hour in range(24):
            feeders_here = win_forecast[win_forecast["hour"] == hour]["feeder_id"].unique()
            by_station = {}
            for f in feeders_here:
                by_station.setdefault(station_of.get(f), []).append(f)

            for station, flist in by_station.items():
                available = win_supply.get((station, hour), float("inf"))

                effective_demand = {}
                for f in flist:
                    base = demand_by_feeder_hour.get((f, hour), 0.0)
                    k = consecutive_off[f]
                    if k > 0:  # coming back from a shed streak this hour
                        base = base * (1 + surge_factor * min(k, surge_cap_hours))
                    effective_demand[f] = base

                # Margin applied once, to the station TOTAL, not per feeder —
                # see feeder24_task_b.py's safety-margin comment for why.
                total_if_all_on = sum(effective_demand.values()) + safety_margin_mw

                if total_if_all_on <= available:
                    chosen_shed = set()
                else:
                    need_to_cut = total_if_all_on - available
                    sheddable = [f for f in flist if f not in critical_set]

                    def sort_key(f):
                        near_limit = (
                            daily_off[f] >= daily_limit_hours or consecutive_off[f] >= consecutive_limit_hours
                        )
                        return (near_limit, priority.get(f, 1.0), -effective_demand[f])

                    sheddable.sort(key=sort_key)

                    chosen_shed = set()
                    cut_so_far = 0.0
                    for f in sheddable:
                        if cut_so_far >= need_to_cut:
                            break
                        chosen_shed.add(f)
                        cut_so_far += effective_demand[f]

                for f in flist:
                    is_shed = f in chosen_shed
                    shed_this_window[(f, hour)] = int(is_shed)
                    if is_shed:
                        consecutive_off[f] += 1
                        daily_off[f] += 1
                    else:
                        consecutive_off[f] = 0

        for (f, hour), shed_val in shed_this_window.items():
            row_id = row_id_by_feeder_hour.get((f, hour))
            if row_id is not None:
                decisions.append((row_id, shed_val))

    return pd.DataFrame(decisions, columns=["row_id", "shed"]).sort_values("row_id").reset_index(drop=True)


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
