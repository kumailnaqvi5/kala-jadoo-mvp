# Latest Run Summary

For teammates without terminal/code access — refresh this GitHub page after being told "pushed, refresh."

**Status: Live — FEEDER-24 competition run, all three tasks finalized and validated this round.**

## What FEEDER-24 is, in plain language

A grid utility gave us real feeder-level data (meters, weather, trip logs, shedding logs) and asked for three things per feeder/station/hour: will it trip (Task A), how much power will it draw (Task B), and if a station can't supply everyone, which feeders should be shed (Task C).

## The numbers (this run)

- **Task A — trip risk:** ROC-AUC **0.761**, F1 **0.326** at the chosen cutoff (0.68). Predicted trip rate 7.9% vs a true ~8.5% — sane, after removing a step that was over-flagging (see below).
- **Task B — demand forecast:** R² **0.843**, RMSE **0.749 MW**, on a genuinely unseen 60-day holdout.
- **Task C — shedding plan:** sheds **21.1%** of feeder-hours. 0 critical feeders ever shed (checked directly against the submission file).

## Why we picked this model

- **Task A:** Random Forest — beat Gradient Boosting and a Random Forest + Gradient Boosting ensemble on cross-validation. Cutoff chosen to maximise F1 on a held-out slice of real history, locked in **before** ever seeing test/scoreboard data.
- **Task B:** Gradient Boosting — a small but consistent edge over Random Forest and an ensemble, measured the same honest way (time-based split, never shuffled).
- **Task C** isn't a trained model — it's a rules-based plan: never shed a `critical` feeder, shed the cheapest-to-shed feeders first when a station would be overloaded, and add a safety buffer sized from Task B's own measured forecast error (measured, not guessed).

## Where it gets it wrong

- **Task A:** trips are naturally rare (~8% of feeder-blocks), so F1 around 0.3 is normal for this kind of rare-event problem, not a sign of a broken model. It will flag some false alarms and miss some real trips.
- **Task B:** nails the predictable patterns (time of day, recent load at that feeder) very well; struggles most on sudden spikes nothing in the data could have predicted.
- **Task C:** only as good as Task B's forecast feeding it. The competition never gave us historical station-level supply data, so we can't fully backtest real-world cost — only confirm the plan behaves sensibly (critical feeders protected, daily/consecutive shed limits respected).

## What's been fixed along the way (so the numbers moving makes sense)

- **Task A data leak:** a "complaints in last 24h" column was quietly seeing into the future on the training data (it was higher specifically in the block that tripped). Fixed by using only the prior day's snapshot. Our honest score is *lower* than our first number — that's the leak going away, not a regression.
- **Timezone bug:** meter timestamps were in UTC while every other file was Pakistan time (UTC+5) — silently misaligning which hours counted as "shed/tripped" vs. clean. Confirmed against a real trip event, then fixed.
- **Sensor faults:** ~8% of raw meter readings were physically impossible (multiple times a feeder's rated capacity) — excluded before using them as training labels.
- **Safety-margin bug:** Task C's shed rate briefly jumped to an alarming 30% because a per-feeder safety buffer was being added to *every* feeder at a station at once, compounding unrealistically. Fixed to apply the buffer once per station instead — shed rate is now a believable 21.1%.
- **Task A calibration:** tried probability calibration to sharpen the cutoff; it actually made the model over-flag (predicted trip rate ~21% vs a true ~8%) without improving accuracy. Removed it — predicted trip rate is now 7.9%, right in line with the true rate.

## Rules we're following

- No external data of any kind — every feature comes from the provided FEEDER-24 files only.
- No hand-editing any submission number — every value comes straight out of code.
- Cutoffs/thresholds locked in from held-out historical data, **never** tuned against the live scoreboard.

## MVP app

The live demo app (link in TEAM_TASKS.md) now runs the real FEEDER-24 pipeline — click **Run FEEDER-24 pipeline**, browse results by station and day, download all 3 submission files. It loads the already-trained models from `models/`; it never retrains. It also accepts a zip of a brand new test-shaped folder, to show the pipeline isn't hardcoded to one dataset.

## Submission status

All three files (`submission_a.csv`, `submission_b.csv`, `submission_c.csv`) validated against the official sample format — columns, row counts, and row_id sets match exactly, zero nulls, zero duplicates, zero critical feeders ever shed. Ready to submit via the Prediction Tally form.

---
_Last updated: 2026-11-28. Refresh again after the next "pushed, refresh."_
