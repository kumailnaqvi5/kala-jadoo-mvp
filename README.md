# Kala Jadoo Developers — Technoverse 5.0 ML MVP

Pre-built "mold" for the competition: an app shell + two training pipelines that
you pour the real dataset into on competition day, instead of building from
scratch under a 6-hour clock.

## Folder structure

```
Kala Jadu/
├── practice_data/              practice CSVs (NOT the real competition data)
│   └── make_practice_data.py   generates them (run once, already done)
├── pipelines/
│   ├── classification_template.py   use if the target is a CATEGORY
│   ├── regression_template.py       use if the target is a NUMBER
│   └── log_experiment.py            shared helper, auto-appends EXPERIMENT_LOG.md
├── models/                     trained model + metadata get saved here
│   ├── model.joblib
│   ├── metadata.json
│   ├── feature_importance.png  which features drive the winning model
│   └── residuals.png / classification_confusion_matrix.png  error analysis
├── app/
│   ├── predict.py              glue code — do not need to touch this
│   └── app.py                  the demo app judges will click through
├── EXPERIMENT_LOG.md           every run, auto-logged — what you tried, the score, did it help
└── requirements.txt
```

## How the pieces fit together

1. A pipeline script (`pipelines/*.py`) reads a CSV, trains + tunes a model,
   evaluates it, and saves two files into `models/`: the trained model
   (`model.joblib`) and a `metadata.json` describing its input columns and
   test-set scores.
2. `app/app.py` reads those two files and **automatically builds an input
   form** from whatever columns are in `metadata.json` — so the app never
   needs code changes, no matter what the real dataset's columns turn out to be.

## Competition-day checklist

1. Read the problem statement. Decide: classification or regression?
2. Put the real dataset CSV in `data/` (create the folder) or anywhere convenient.
3. Open the matching template (`pipelines/classification_template.py` or
   `regression_template.py`) and edit the two settings at the top:
   `DATA_PATH` and `TARGET_COLUMN`.
4. Run it: `python pipelines/classification_template.py` (or the regression one).
   **This takes ~10-11 minutes** (it compares 3 models — Random Forest,
   Gradient Boosting, and an ensemble of both — sequentially, on purpose, for
   reliability). It isn't hung; let it finish. Read the printed EDA, model
   comparison, and the auto-generated justification text — this is what Kashaf
   turns into the judge explanation.
5. If the train/validation gap warning prints, go back and simplify the model
   or tune further before moving on — don't ignore it.
6. Launch the app: `streamlit run app/app.py` — confirm the form matches the
   real columns and a prediction comes back correctly.
7. Check `EXPERIMENT_LOG.md` — the run you just did was logged automatically.
   Add a one-line note by hand if there's context worth remembering.
8. Rehearse the demo: problem → approach → why this model → metrics → live demo.

## One-time setup (do this before competition day)

```powershell
cd "C:\Kala Jadu"
pip install -r requirements.txt
python practice_data\make_practice_data.py
python pipelines\classification_template.py
python pipelines\regression_template.py
streamlit run app\app.py
```

Click through the app with the practice data once so the whole flow — train,
save, load, predict, display — is familiar before the real clock starts.

## Notes on the judging criteria (from the official guide)

- A trained model alone does **not** count — it must be integrated into a
  working app, which is why this whole scaffold exists.
- Tune hyperparameters only against train/validation data; the test set is
  evaluated exactly once at the end of each pipeline script. Don't go back and
  adjust thresholds after seeing test results — it's explicitly penalized.
- Be ready to justify the model choice and hyperparameters out loud — both
  templates print a fill-in-the-blanks justification you can read from.
- Ties are broken by fewer resubmissions and less time taken — do one careful
  pass rather than many rushed ones.
