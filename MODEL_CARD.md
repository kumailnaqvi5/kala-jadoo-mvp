# MODEL_CARD.md — FEEDER-24 (Kala Jadoo Developers)

## Data preparation

- **Task A** (trip risk): used the provided `task_a_labels.csv` directly (already feeder × date × block, with `trip` and `complaints_24h`). Joined feeder static attributes (`feeders.csv`), calendar flags (`calendar.csv`), block-level weather aggregates, and a `trips_recent` feature — trailing 7-day trip count per feeder, computed with a strict shift so the current day/block is never included (no leakage).
- **complaints_24h leakage fix (Task A)**: verified empirically that train's `complaints_24h` is measurably higher (in 75% of mixed-outcome feeder-days, +1.75 on average) specifically in the block that actually tripped that day, versus its own sibling blocks — it partly reflects complaints caused by the trip itself. Test's version is confirmed constant across all 4 blocks of a day (a clean pre-day snapshot), so the raw per-block train value would teach the model a signal test can never provide. Replaced it with the prior day's end-of-day (block 3) value for training — the latest point guaranteed to predate every block of the target day.
- **Task B** (demand): built training labels from `meter_readings.csv`, **excluding** any (feeder, hour) that overlapped a scheduled shed, an unplanned trip, or the single hour immediately after one of those ends. Raw meter `load` during a shed/tripped hour does not reflect true demand (per the problem statement), so those hours are not valid labels — only clean (feeder, hour) pairs were used. Joined feeder static attributes, calendar flags, hourly weather, and two recent-demand lag features (see below).
- **Sensor-fault filter (Task B)**: ~7.8% of raw meter readings are physically impossible (up to 11,122 MW on a feeder rated for ~9 MW — meters get replaced/reconfigured per the problem statement). Excluded any reading above 2x a feeder's rated capacity before using it as a label.
- **Timezone fix (Task B)**: the problem statement notes meter `ts` is sent in UTC while every other file (calendar, weather, shedding/trip logs) is PKT. Verified this directly against a real trip event — the meter's zero-load window sat exactly 5 hours before the trip log's stated time in raw `ts`. Converted meter timestamps to PKT (+5h) before every downstream join; left unfixed, this silently misaligned the shed/trip exclusion logic against the wrong hours.
- **Recent-demand lag features (Task B)**: added `recent_mean_load` and `recent_same_hour_mean` — a feeder's average clean demand, and its average demand at that same hour-of-day, over the trailing 7 days only (never more), since that's the most history a real test window ever provides. Built identically on train (strict trailing window per row) and test (each window's own 7-day history, cleaned the same way).
- Both tasks join on `feeder_id`/`date`/`hour`/`block` exactly as given; no external data used.

## Validation approach and results

Both tasks use a **time-based** split (never a random/shuffled split, since this is a time series): the last 60 days of the training period held out as validation, model fit only on the period before that.

- **Task A**: Random Forest selected. Validation ROC-AUC on the genuinely unseen last-60-days slice: **0.764** (F1 at chosen cut-off: 0.328). This is *lower* than an earlier run (0.882) — deliberately: that number was inflated by the complaints_24h leakage described above. 0.764 is the honest figure after the fix, and should actually hold up on the real scoreboard, unlike the inflated one.
- **Task B**: Gradient Boosting selected. Validation R² **0.843**, RMSE **0.749 MW** on the same unseen 60-day slice — a large improvement over an earlier pass (R² 0.470) once the timezone fix and recent-demand lag features were added. `recent_same_hour_mean` is now the single strongest feature.
- **Task C**: greedy plan sheds 12.2% of feeder-hours (rerun with the improved Task B forecast); 0 critical feeders ever shed (verified directly against the submission file).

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
