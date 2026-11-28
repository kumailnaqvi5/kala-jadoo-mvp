# MODEL_CARD.md — FEEDER-24 (Kala Jadoo Developers)

## Data preparation

- **Task A** (trip risk): used the provided `task_a_labels.csv` directly (already feeder × date × block, with `trip` and `complaints_24h`). Joined feeder static attributes (`feeders.csv`), calendar flags (`calendar.csv`), block-level weather aggregates, and a `trips_recent` feature — trailing 7-day trip count per feeder, computed with a strict shift so the current day/block is never included (no leakage).
- **complaints_24h leakage fix (Task A)**: verified empirically that train's `complaints_24h` is measurably higher (in 75% of mixed-outcome feeder-days, +1.75 on average) specifically in the block that actually tripped that day, versus its own sibling blocks — it partly reflects complaints caused by the trip itself. Test's version is confirmed constant across all 4 blocks of a day (a clean pre-day snapshot), so the raw per-block train value would teach the model a signal test can never provide. Replaced it with the prior day's end-of-day (block 3) value for training — the latest point guaranteed to predate every block of the target day.
- **Recent load/voltage features (Task A)**: added `recent_mean_load`, `recent_mean_voltage`, and `loading_ratio` (`recent_mean_load / capacity_mw`) by reusing Task B's exact cleaned-meter pipeline (sensor-fault filter, shed/trip/pick-up exclusion, PKT timezone fix), so both tasks see the same leakage-safe picture of "recent" conditions. `feeder_id` itself was also added directly as a categorical feature.
- **Task B** (demand): built training labels from `meter_readings.csv`, **excluding** any (feeder, hour) that overlapped a scheduled shed, an unplanned trip, or the single hour immediately after one of those ends. Raw meter `load` during a shed/tripped hour does not reflect true demand (per the problem statement), so those hours are not valid labels — only clean (feeder, hour) pairs were used. Joined feeder static attributes, calendar flags, hourly weather, and two recent-demand lag features (see below).
- **Meter cleaning (all tasks, one shared routine `clean_meter_readings`)**, from a full audit of the raw files:
  - **kW readings rescaled, not dropped**: the ~7.8% of readings above 2x rated capacity (up to 11,122 "MW") all sit on seven feeders (F04, F05, F13, F15, F24, F26, F33) *before* a meter swap and run ~1000x their normal level — the old meters reported kW. Dividing by 1000 recovers ~35.7k readings, including summer 2025 for several feeders (the test windows are Jul–Oct 2026).
  - **Link-drop zeros removed**: ~4.1k train / ~1.1k test readings are exactly 0 MW and 0 kV with no shed or trip logged — dropped links, not real demand. They (and the inflated pick-up hour right after) are excluded from labels and from every recent/lag feature.
  - **Midnight shedding events fixed**: events logged as e.g. `22:00–00:00` were parsed with the end on the *same* date (before the start), so only the first hour was excluded and the zero / pick-up hours leaked in as "clean demand". The end now rolls to the next day.
  - **Exact duplicate readings** dropped.
  - Checked and found clean: trip-log/label agreement (exact), PKT timezones on every log, supply units, calendar coverage.
- **Timezone fix (Task B)**: the problem statement notes meter `ts` is sent in UTC while every other file (calendar, weather, shedding/trip logs) is PKT. Verified this directly against a real trip event — the meter's zero-load window sat exactly 5 hours before the trip log's stated time in raw `ts`. Converted meter timestamps to PKT (+5h) before every downstream join; left unfixed, this silently misaligned the shed/trip exclusion logic against the wrong hours.
- **Recent-demand lag features (Task B)**: added `recent_mean_load` and `recent_same_hour_mean` — a feeder's average clean demand, and its average demand at that same hour-of-day, over the trailing 7 days only (never more), since that's the most history a real test window ever provides. Built identically on train (strict trailing window per row) and test (each window's own 7-day history, cleaned the same way).
- Both tasks join on `feeder_id`/`date`/`hour`/`block` exactly as given; no external data used.

## Validation approach and results

Both tasks use a **time-based** split (never a random/shuffled split, since this is a time series): the last 60 days of the training period held out as validation, model fit only on the period before that.

- **Task A**: Random Forest selected. Validation ROC-AUC on the genuinely unseen last-60-days slice: **0.755** (F1 at chosen cut-off: **0.332**), with the corrected meter cleaning and two added features (station-wide recent trip rate, heat × wind). The previous version scored 0.761 / 0.326 — a wash within noise; kept so that code, model, MVP and submission all use the same corrected cleaning. This is *lower* than an early run (0.882) — deliberately: that number was inflated by the complaints_24h leakage described above; 0.761 is the honest figure after the fix. Also tried wrapping the model in isotonic probability calibration — reverted it after confirming it skewed the flagging rate (predicted trip rate ~21% vs a true ~8%) without improving AUC or F1. With calibration removed, predicted trip rate is **7.9%** against a true validation rate of 8.5%.
- **Task B**: Gradient Boosting selected. Validation R² **0.938**, RMSE **0.460 MW** on the unseen 60-day slice after the meter-cleaning audit above (was 0.843 / 0.749). Part of that jump is cleaner validation labels, so we also scored old and new models on the *identical* validation rows: RMSE **0.459 vs 0.491** — a genuine improvement, not a relabelling artefact. Same-hour-yesterday and same-hour-last-week lags were added too (on their own they were neutral).
- **Task C**: replayed the official cost rules (unserved load × priority, station overload, pick-up surge, critical / daily / consecutive charges) on the 60 held-out validation days, using Task B's validation forecasts as the plan's input and actual demand as "real" demand (station supply synthesised from the test supply-to-forecast ratios, 3 seeds). The new planner + margin below cut replay cost by **~19%** vs the previous plan, consistently across all seeds. Sheds 16.9% of test feeder-hours; 0 critical feeders shed.

## Model choices and tuning

- **Task A**: compared Random Forest, Histogram Gradient Boosting, and a soft-voting ensemble of the two (3-fold CV ROC-AUC, pre-validation training period only); Random Forest won and was tuned via grid search (`n_estimators`, `max_depth`, `min_samples_leaf`). Isotonic probability calibration was tried and reverted (see validation results above).
- **Task B**: compared Random Forest, Histogram Gradient Boosting and an RF+GB ensemble on the chronological holdout (R² 0.829 / 0.843 / 0.841); Gradient Boosting won and is the only model refit in the final pipeline. k-fold CV was deliberately avoided since shuffling would leak future rows into "earlier" folds.

## Classification cut-off (Task A)

Cut-off chosen to maximise F1 on the validation slice **only**, before any test/scoreboard score was seen: **0.65** (validation F1 0.332). Never adjusted after seeing a test result, per the rules.

## Safety margin for the shedding plan (Task C)

Task C is a rules-based greedy policy, not a trained model, built on Task B's forecast:
- Never sheds a `critical` feeder (shedding one is a no-op charged at a flat rate per the rules, so there is no upside to ever doing it).
- Adds a **safety margin of 1.5 MW** to each station-hour's total forecast demand (applied once per station, not per feeder — per-feeder compounding was an earlier bug). Chosen by the validation cost replay above over margins 0–3 MW: too little margin causes station-wide overloads (every feeder charged, critical ones included), too much over-sheds. 1.5 MW also matches the 85th percentile of Task B's station-level validation under-prediction (1.53 MW).
- When a station would be overloaded, picks feeders by **true cost per MW removed**: demand × `priority_weight`, plus the 15-per-hour charge if shedding that feeder would break its 6-hour daily or 2-hour consecutive limit. The replay showed ~43% of the old plan's cost was those limit charges. Feeders that turn out unnecessary after the target is met are dropped again (most expensive first), and if a station would overload even with everything sheddable off, nothing is shed (every feeder loses the hour anyway, so shedding only adds charges).
- Applies the pick-up-surge formula (`demand × (1 + 0.12 × k)`, k capped at 3) to our own planned shed streak when deciding whether a station would be overloaded.
- This uses our *predicted* demand, not real demand — real-world overload risk beyond our control is the residual risk from forecast error in Task B, which the safety margin above is meant to partially absorb.

## Model size and run time

- **Model size:** 8.5 MB total (`models/feeder24_task_a/model.joblib` 7.6 MB + `models/feeder24_task_b/model.joblib` 0.9 MB). Task C has no model — it's a rules pass, not trained.
- **Full run time** (data load + cleaning + feature build + model comparison + fit + predict, Tasks A+B+C together, single run, not parallelised): on the order of several minutes end-to-end on a standard laptop CPU — Task B's trailing-7-day lag-feature construction (looped per feeder/date over ~350k clean meter rows) is the dominant cost; Task A is markedly faster given its ~5x smaller feature table; Task C runs in seconds (no training).
- **MVP inference-only run** (loading the already-trained models and predicting on `data/FEEDER-24/test`, what the app actually does on each click of "Run FEEDER-24 pipeline"): well under a minute — no model fitting happens in this path at all.
