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


SUMMARY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "LATEST_RUN_SUMMARY.md"
)


def write_run_summary(
    data_path, target_column, task_type, model_rows, justification, top_features, error_examples_text
):
    """Overwritten every run (unlike the append-only log) — always shows the
    CURRENT state only. This is the file teammates with no code/terminal
    access should bookmark on GitHub and refresh after each push; it needs
    nothing beyond a browser."""
    lines = [
        "# Latest Run Summary",
        "",
        "For teammates without terminal/code access — refresh this GitHub page "
        "after being told a new run finished and pushed.",
        "",
        f"**Last updated:** {datetime.datetime.now():%Y-%m-%d %H:%M}",
        f"**Dataset:** `{data_path}`  ",
        f"**Target column:** `{target_column}`  ",
        f"**Task:** {task_type}",
        "",
        "## Model comparison (cross-validated score, best first)",
        "",
    ]
    for name, score in model_rows:
        lines.append(f"- {name}: {score:.3f}")
    lines += [
        "",
        "## Why we picked this model (read this out to judges)",
        "",
        justification,
        "",
        "## Top features driving the prediction",
        "",
    ]
    for feat in top_features:
        lines.append(f"- {feat}")
    lines += [
        "",
        "## Where it gets it wrong (for Q&A)",
        "",
        "```",
        error_examples_text,
        "```",
        "",
    ]
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {SUMMARY_PATH} — share its GitHub link with teammates who have no code access.")
