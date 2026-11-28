# Latest Run Summary

For teammates without terminal/code access — refresh this GitHub page after being told "pushed, refresh."

**Status: Live — FEEDER-24 competition run, all three tasks finalized and validated this round.**

## What FEEDER-24 is, in plain language

A grid utility gave us real feeder-level data (meters, weather, trip logs, shedding logs) and asked for three things per feeder/station/hour: will it trip (Task A), how much power will it draw (Task B), and if a station can't supply everyone, which feeders should be shed (Task C).

## The numbers (this run)

- **Task A — trip risk:** ROC-AUC **0.774**, F1 **0.343** at the chosen cutoff (0.68), up from 0.761 / 0.326 — mainly from a new "how loaded is this feeder in this 6-hour block" feature (overload is the most common trip cause).
- **Task B — demand forecast:** R² **0.938**, RMSE **0.460 MW** on a genuinely unseen 60-day holdout (was 0.843 / 0.749). On the exact same rows, the new model's error is 0.459 vs 0.491 for the old one.
- **Task C — shedding plan:** sheds **16.1%** of feeder-hours. Replaying the official cost rules on held-out days, it costs about **33% less** than the previous plan. 0 critical feeders ever shed.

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
- **"Sensor faults" were really kW readings:** ~8% of raw meter readings looked impossible (about 1000x a feeder's capacity). A data audit showed they all come from seven old meters that reported kilowatts instead of megawatts until they were swapped. We now divide them by 1000 instead of throwing them away, recovering ~35,700 readings.
- **Dropped-link zeros:** thousands of readings were exactly 0 with no shedding or trip logged — the meter's link dropped, not real zero demand. They were being used as "real" demand; now removed.
- **Midnight shedding bug:** shedding logged as e.g. 22:00–00:00 was read as ending before it started, so only its first hour was excluded. Fixed.
- **Safety-margin bug:** Task C's shed rate briefly jumped to 30% because a per-feeder buffer was added to every feeder at once. Fixed to apply once per station.
- **Task C penalties:** 43% of the old plan's replayed cost was the 15-per-hour charge for shedding a feeder more than 6 hours a day or 2 hours in a row. The planner now counts that charge when choosing which feeder to shed, and the margin (1.5 MW) was picked by replaying the official cost rules on held-out days.
- **Task A calibration:** tried probability calibration to sharpen the cutoff; it actually made the model over-flag (predicted trip rate ~21% vs a true ~8%) without improving accuracy. Removed it.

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
