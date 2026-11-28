# Kala Jadoo Developers — FEEDER-24 (Technoverse 5.0)

Trip-risk classification (Task A), demand forecasting (Task B), and a
load-shedding plan (Task C) for a 40-feeder / 5-grid-station utility network.
Full methodology, validation numbers, and model size/run time are in
[MODEL_CARD.md](MODEL_CARD.md). A plain-language status update for teammates
is in [LATEST_RUN_SUMMARY.md](LATEST_RUN_SUMMARY.md).

## Folder structure

```
Kala Jadu/
├── data/FEEDER-24/             competition data: feeders.csv, calendar.csv,
│                                test/ (committed, used by the app) — train/
│                                is gitignored (large, only needed to refit)
├── pipelines/
│   ├── feeder24_common.py      shared cleaning + feature-engineering helpers
│   ├── feeder24_task_a.py      trains Task A (trip risk) end-to-end, writes
│   │                           submissions/submission_a.csv
│   ├── feeder24_task_b.py      trains Task B (demand forecast) end-to-end,
│   │                           writes submissions/submission_b.csv
│   ├── feeder24_task_c.py      builds Task C's shedding plan from Task B's
│   │                           forecast, writes submissions/submission_c.csv
│   └── feeder24_inference.py   inference-ONLY versions of A/B/C — loads the
│                               already-trained models, never retrains; this
│                               is what the MVP app calls
├── models/
│   ├── feeder24_task_a/        model.joblib, threshold.txt
│   └── feeder24_task_b/        model.joblib, safety_margin_mw.txt
├── submissions/                submission_a.csv, submission_b.csv, submission_c.csv
├── app/app.py                  the MVP — see below
└── requirements.txt
```

## Running the MVP

```powershell
streamlit run app/app.py
```

Click **Run FEEDER-24 pipeline** — it loads the already-trained models and
runs them on `data/FEEDER-24/test` (or an uploaded zip of a new test-shaped
folder: same columns, different window). No retraining, no hand-edited
numbers — every prediction comes from `feeder24_inference.py`. The app shows
a network-wide overview (risk and shedding by station, a station×day
heatmap), then lets you drill into one station/day, and gives download
buttons for all three submission files.

## Re-running the training pipelines

Needs `data/FEEDER-24/train/` (not committed — see `.gitignore`; get it from
the original competition zip). From the repo root:

```powershell
python pipelines/feeder24_task_a.py
python pipelines/feeder24_task_b.py
python pipelines/feeder24_task_c.py
```

Run in that order — Task C reads Task B's forecast output.

## Rules followed

- No external data — every feature is built from the provided FEEDER-24 files only.
- No hand-edited predictions — every submitted number comes out of code.
- Classification cut-off and the Task C safety margin were both locked in from
  held-out validation data, before ever seeing a test/scoreboard score.
