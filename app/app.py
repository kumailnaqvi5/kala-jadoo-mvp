"""
FEEDER-24 MVP — Kala Jadoo Developers.

Runs the already-trained Task A/B/C models (loaded from models/) on a
test-shaped data folder: no retraining, no hand-edited numbers. Defaults to
the bundled competition test set; a judge or teammate can instead upload a
zip of a new test-shaped folder to confirm the pipeline isn't hardcoded to
one dataset. See MODEL_CARD.md for full methodology.

Run with:  streamlit run app/app.py
"""

import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "pipelines"))
import feeder24_inference as inf  # noqa: E402

st.set_page_config(page_title="FEEDER-24 — Kala Jadoo Developers", page_icon="⚡", layout="wide")

st.title("⚡ FEEDER-24: Trip Risk, Demand Forecast & Shedding Plan")
st.caption(
    "Loads the already-trained models from `models/` and runs them on a test-shaped data "
    "folder — no retraining, nothing hand-edited. Methodology and validation numbers are in "
    "MODEL_CARD.md."
)

DEFAULT_DIR = str(ROOT / "data" / "FEEDER-24" / "test")

if "data_dir" not in st.session_state:
    st.session_state["data_dir"] = DEFAULT_DIR
if "results" not in st.session_state:
    st.session_state["results"] = None

with st.sidebar:
    st.header("Data source")
    source = st.radio(
        "Run on:",
        ["Bundled competition test set", "Upload a new test-shaped folder (.zip)"],
    )
    if source.startswith("Upload"):
        st.caption(
            "Zip must contain, at its top level: task_a_rows.csv, task_b_rows.csv, "
            "meter_readings.csv, weather.csv, trip_log.csv, shedding_log.csv, "
            "station_supply.csv"
        )
        upload = st.file_uploader("Test-shaped folder (.zip)", type="zip")
        if upload is not None:
            extract_dir = Path(tempfile.mkdtemp(prefix="feeder24_upload_"))
            with zipfile.ZipFile(upload) as zf:
                zf.extractall(extract_dir)
            entries = list(extract_dir.iterdir())
            if len(entries) == 1 and entries[0].is_dir():
                extract_dir = entries[0]
            st.session_state["data_dir"] = str(extract_dir)
    else:
        st.session_state["data_dir"] = DEFAULT_DIR

    data_dir = st.session_state["data_dir"]
    st.caption(f"Using folder:\n`{data_dir}`")

missing = inf.check_data_folder(data_dir)
if missing:
    st.error(f"This folder is missing required files: {', '.join(missing)}")
    st.stop()

run = st.button("Run FEEDER-24 pipeline", type="primary")

if run:
    with st.spinner("Task A — trip risk..."):
        sub_a, detail_a = inf.run_task_a(data_dir)
    with st.spinner("Task B — demand forecast..."):
        sub_b, detail_b = inf.run_task_b(data_dir)
    with st.spinner("Task C — shedding plan..."):
        sub_c, detail_c, margin = inf.run_task_c(data_dir, detail_b)
    st.session_state["results"] = {
        "sub_a": sub_a, "detail_a": detail_a,
        "sub_b": sub_b, "detail_b": detail_b,
        "sub_c": sub_c, "detail_c": detail_c,
        "margin": margin,
    }

results = st.session_state["results"]
if results is None:
    st.info("Click **Run FEEDER-24 pipeline** to generate predictions for this data folder.")
    st.stop()

sub_a, detail_a = results["sub_a"], results["detail_a"]
sub_b, detail_b = results["sub_b"], results["detail_b"]
sub_c, detail_c = results["sub_c"], results["detail_c"]
margin = results["margin"]

st.success(f"Done — {len(sub_a)} trip-risk rows, {len(sub_b)} demand rows, {len(sub_c)} shedding decisions.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Predicted trip rate", f"{sub_a['trip_flag'].mean():.1%}")
m2.metric("Mean forecast demand", f"{sub_b['demand_mw'].mean():.2f} MW")
m3.metric("Shed rate", f"{sub_c['shed'].mean():.1%}")
m4.metric("Safety margin (per station-hr)", f"{margin:.2f} MW")

st.divider()
st.subheader("Browse by station and day")

stations = sorted(detail_a["grid_station"].dropna().unique())
dates = sorted(pd.to_datetime(detail_a["date"]).dt.date.unique())

fc1, fc2 = st.columns(2)
station_filter = fc1.selectbox("Grid station", ["All"] + list(stations))
date_filter = fc2.selectbox("Date", ["All"] + list(dates))


def apply_filters(df):
    out = df.copy()
    if station_filter != "All":
        out = out[out["grid_station"] == station_filter]
    if date_filter != "All":
        out = out[pd.to_datetime(out["date"]).dt.date == date_filter]
    return out


tab_a, tab_b, tab_c = st.tabs(["Trip risk (A)", "Demand forecast (B)", "Shedding plan (C)"])

with tab_a:
    view = apply_filters(detail_a).sort_values(["date", "block", "feeder_id"])
    st.dataframe(view, use_container_width=True, hide_index=True)
    if len(view):
        st.bar_chart(view.groupby("block")["trip_flag"].mean(), x_label="Block", y_label="Predicted trip rate")

with tab_b:
    view = apply_filters(detail_b).sort_values(["date", "hour", "feeder_id"])
    st.dataframe(view, use_container_width=True, hide_index=True)
    if len(view):
        st.line_chart(view.groupby("hour")["demand_mw"].mean(), x_label="Hour", y_label="Mean forecast demand (MW)")

with tab_c:
    view = apply_filters(detail_c).sort_values(["date", "hour", "feeder_id"])
    st.dataframe(view, use_container_width=True, hide_index=True)
    if len(view):
        st.bar_chart(view.groupby("hour")["shed"].mean(), x_label="Hour", y_label="Fraction of feeders shed")

st.divider()
st.subheader("Download submission files")
d1, d2, d3 = st.columns(3)
d1.download_button("submission_a.csv", sub_a.to_csv(index=False), "submission_a.csv", "text/csv")
d2.download_button("submission_b.csv", sub_b.to_csv(index=False), "submission_b.csv", "text/csv")
d3.download_button("submission_c.csv", sub_c.to_csv(index=False), "submission_c.csv", "text/csv")
