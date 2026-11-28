"""
FEEDER-24 — Task C: shedding plan.

Not a trained model — a rules-based greedy decision policy built on top of
Task B's demand forecast. For every (window, station, hour), decide which
feeders to shed so total on-load stays under available_mw, preferring to
shed low-priority (cheap-to-shed) feeders first, never shedding a critical
feeder (shedding one accomplishes nothing but a flat 30/hr charge, per the
rules), and favouring feeders that aren't already near their daily (6h) or
consecutive (2h) shed limits.

The actual decision loop lives in feeder24_common.build_shedding_plan, so
both this script and the MVP app (pipelines/feeder24_inference.py) share
exactly one copy of it.

Requires models/feeder24_task_b/test_demand_forecast.csv to exist — run
feeder24_task_b.py first.
"""

import os

import pandas as pd

from feeder24_common import build_shedding_plan, load_feeders

DATA_DIR = "data/FEEDER-24"
FORECAST_PATH = "models/feeder24_task_b/test_demand_forecast.csv"

feeders = load_feeders()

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

submission = build_shedding_plan(forecast, supply, feeders, SAFETY_MARGIN_MW, policy="cost_per_mw")

os.makedirs("submissions", exist_ok=True)
submission.to_csv("submissions/submission_c.csv", index=False)
print(f"Wrote submissions/submission_c.csv  shape={submission.shape}  shed rate={submission['shed'].mean():.3f}")
