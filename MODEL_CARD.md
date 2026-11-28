# MODEL_CARD.md — FEEDER-24 (Kala Jadoo Developers)

## Data preparation

- **Task A** (trip risk): used the provided `task_a_labels.csv` directly (already feeder × date × block, with `trip` and `complaints_24h`). Joined feeder static attributes (`feeders.csv`), calendar flags (`calendar.csv`), block-level weather aggregates, and a `trips_recent` feature — trailing 7-day trip count per feeder, computed with a strict shift so the current day/block is never included (no leakage).
- **Task B** (demand): built training labels from `meter_readings.csv`, **excluding** any (feeder, hour) that overlapped a scheduled shed, an unplanned trip, or the single hour immediately after one of those ends. Raw meter `load` during a shed/tripped hour does not reflect true demand (per the problem statement), so those hours are not valid labels — only clean (feeder, hour) pairs were used. Joined feeder static attributes, calendar flags, and hourly weather.
- **Sensor-fault filter (Task B)**: ~7.8% of raw meter readings are physically impossible (up to 11,122 MW on a feeder rated for ~9 MW — meters get replaced/reconfigured per the problem statement). Excluded any reading above 2x a feeder's rated capacity before using it as a label. Left in, these readings alone dropped validation R² to -456,925; removing them brought it to 0.470.
- Both tasks join on `feeder_id`/`date`/`hour`/`block` exactly as given; no external data used.

## Validation approach and results

Both tasks use a **time-based** split (never a random/shuffled split, since this is a time series): the last 60 days of the training period held out as validation, model fit only on the period before that.

- **Task A**: Random Forest selected (3-fold CV ROC-AUC 0.855 on the train period vs. 0.850 ensemble, 0.827 Gradient Boosting). Validation ROC-AUC on the genuinely unseen last-60-days slice: **0.882**.
- **Task B**: Gradient Boosting selected. Validation R² **0.470**, RMSE **1.505 MW** on the same unseen 60-day slice. First attempt (before the sensor-fault fix below) scored R² of -456,925 — a real data-cleaning bug, not a modelling one.
- **Task C**: greedy plan sheds 13.9% of feeder-hours; 0 critical feeders ever shed (verified directly against the submission file).

## Model choices and tuning

- **Task A**: compared Logistic Regression baseline, Random Forest, Histogram Gradient Boosting, and a soft-voting ensemble of the latter two. Random Forest tuned via grid search (`n_estimators`, `max_depth`, `min_samples_leaf`) on 3-fold CV restricted to the pre-validation training period only.
- **Task B**: given ~450k candidate training rows, skipped exhaustive grid search (would multiply runtime for little benefit at this volume) in favour of one well-reasoned hyperparameter setting per model type, compared on the same time-based holdout as Task A. k-fold CV was deliberately avoided for Task B's comparison since shuffling would leak future rows into "earlier" folds — a chronological holdout is the methodologically correct comparison for a time series regardless of speed.

## Classification cut-off (Task A)

Cut-off chosen to maximise F1 on the validation slice **only**, before any test/scoreboard score was seen: **0.75** (validation F1 0.472). Never adjusted after seeing a test result, per the rules.

## Safety margin for the shedding plan (Task C)

Task C is a rules-based greedy policy, not a trained model, built on Task B's forecast:
- Never sheds a `critical` feeder (shedding one is a no-op charged at a flat rate per the rules, so there is no upside to ever doing it).
- When a station would be overloaded, sheds non-critical feeders in ascending `priority_weight` order (cheapest unserved-load cost first), preferring feeders not already at their daily (6h) or consecutive-hour (2h) limits.
- Applies the pick-up-surge formula (`demand × (1 + 0.12 × k)`, k capped at 3) to our own planned shed streak when deciding whether a station would be overloaded.
- This uses our *predicted* demand, not real demand — real-world overload risk beyond our control is the residual risk from forecast error in Task B.

## Model size and run time

- Task A: Random Forest, ~200–300 trees, run time (data prep + model comparison + fit): see run log.
- Task B: Random Forest / Gradient Boosting / ensemble, run time: see run log.
- Task C: no training time — a direct rules pass over the forecast, runs in seconds.
