"""
Shared helper: both pipeline templates call this at the end of every run to
append one row to EXPERIMENT_LOG.md automatically. Nobody has to remember to
log anything by hand under time pressure, and it answers "what did you try,
and did it help?" directly from a file instead of from memory.
"""

import datetime
import os

LOG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "EXPERIMENT_LOG.md"
)

_HEADER = (
    "# Experiment Log\n\n"
    "Auto-appended by the pipeline scripts after every run. Add a short note by "
    "hand in the last column if you want extra context for a specific row.\n\n"
    "| When | Data | Target | Task | Metric | Baseline | Winner model | Winner CV score | Test score | Notes |\n"
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
)


def log_experiment(
    data_path, target_column, task_type, metric_name, baseline_score, winner_name, winner_score, test_score
):
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w") as f:
            f.write(_HEADER)
    row = (
        f"| {datetime.datetime.now():%Y-%m-%d %H:%M} | {data_path} | {target_column} | "
        f"{task_type} | {metric_name} | {baseline_score:.3f} | {winner_name} | "
        f"{winner_score:.3f} | {test_score:.3f} | |\n"
    )
    with open(LOG_PATH, "a") as f:
        f.write(row)
    print(f"\nLogged this run to {LOG_PATH}")
