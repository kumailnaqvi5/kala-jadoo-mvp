"""
FEEDER-24 — Task C: shedding plan.

Not a trained model — a rules-based greedy decision policy built on top of
Task B's demand forecast. For every (window, station, hour), decide which
feeders to shed so total on-load stays under available_mw, preferring to
shed low-priority (cheap-to-shed) feeders first, never shedding a critical
feeder (shedding one accomplishes nothing but a flat 30/hr charge, per the
rules), and favouring feeders that aren't already near their daily (6h) or
consecutive (2h) shed limits.

Requires models/feeder24_task_b/test_demand_forecast.csv to exist — run
feeder24_task_b.py first.
"""

import os

import pandas as pd

from feeder24_common import load_feeders

DATA_DIR = "data/FEEDER-24"
FORECAST_PATH = "models/feeder24_task_b/test_demand_forecast.csv"
SURGE_FACTOR = 0.12
SURGE_CAP_HOURS = 3
DAILY_LIMIT_HOURS = 6
CONSECUTIVE_LIMIT_HOURS = 2

feeders = load_feeders()
critical_set = set(feeders.loc[feeders["critical"] == 1, "feeder_id"])
priority = feeders.set_index("feeder_id")["priority_weight"].to_dict()
station_of = feeders.set_index("feeder_id")["grid_station"].to_dict()

# Safety margin: measured from Task B's own validation under-prediction (85th
# percentile), not a guessed number. No historical station_supply.csv exists
# to backtest a true cost replay, so this is the data-grounded alternative —
# applied only to THIS planning step, never to the submission_b.csv forecast
# itself (which stays the unbiased point estimate it's actually scored on).
margin_path = "models/feeder24_task_b/safety_margin_mw.txt"
with open(margin_path) as f:
    SAFETY_MARGIN_MW = float(f.read().strip())
print(f"Applying Task B's measured safety margin to planning: +{SAFETY_MARGIN_MW:.3f} MW per station-hour total")

forecast = pd.read_csv(FORECAST_PATH)
forecast["date"] = pd.to_datetime(forecast["date"])
supply = pd.read_csv(os.path.join(DATA_DIR, "test/station_supply.csv"))
supply["date"] = pd.to_datetime(supply["date"])

decisions = []  # (row_id, shed)

for window_id, win_forecast in forecast.groupby("window_id"):
    win_forecast = win_forecast.sort_values("hour")
    win_supply = supply[supply["window_id"] == window_id].set_index(["grid_station", "hour"])["available_mw"]

    consecutive_off = {f: 0 for f in win_forecast["feeder_id"].unique()}
    daily_off = {f: 0 for f in win_forecast["feeder_id"].unique()}
    row_id_by_feeder_hour = win_forecast.set_index(["feeder_id", "hour"])["row_id"].to_dict()
    demand_by_feeder_hour = win_forecast.set_index(["feeder_id", "hour"])["demand_mw"].to_dict()

    shed_this_window = {}  # (feeder, hour) -> 0/1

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
                    base = base * (1 + SURGE_FACTOR * min(k, SURGE_CAP_HOURS))
                effective_demand[f] = base

            # Margin applied once, to the station TOTAL, not per feeder — this
            # reflects that individual feeders' forecast errors partly cancel
            # out in aggregate, rather than assuming every feeder is
            # simultaneously at its own worst-case under-prediction.
            total_if_all_on = sum(effective_demand.values()) + SAFETY_MARGIN_MW

            if total_if_all_on <= available:
                chosen_shed = set()
            else:
                need_to_cut = total_if_all_on - available
                sheddable = [f for f in flist if f not in critical_set]

                def sort_key(f):
                    near_limit = (
                        daily_off[f] >= DAILY_LIMIT_HOURS or consecutive_off[f] >= CONSECUTIVE_LIMIT_HOURS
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

submission = pd.DataFrame(decisions, columns=["row_id", "shed"]).sort_values("row_id").reset_index(drop=True)
os.makedirs("submissions", exist_ok=True)
submission.to_csv("submissions/submission_c.csv", index=False)
print(f"Wrote submissions/submission_c.csv  shape={submission.shape}  shed rate={submission['shed'].mean():.3f}")
