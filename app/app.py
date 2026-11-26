"""
The demo app judges will click through. It reads whatever model + metadata
pipelines/*.py last saved into models/, and builds an input form automatically
from the feature names — so this file does NOT need to change on competition
day, no matter what the real dataset's columns are.

Run with:  streamlit run app/app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parent))
from predict import load_metadata, load_model, model_is_ready, predict

st.set_page_config(page_title="Kala Jadoo Developers — ML MVP", page_icon="✨")
st.title("Kala Jadoo Developers")
st.caption("End-to-end ML MVP — Technoverse 5.0")

if not model_is_ready():
    st.warning(
        "No trained model found yet. Run one of the pipeline scripts first, e.g.:\n\n"
        "`python pipelines/classification_template.py`\n\n"
        "or\n\n"
        "`python pipelines/regression_template.py`"
    )
    st.stop()

metadata = load_metadata()
model = load_model()

st.subheader(f"Task type: {metadata['task_type'].capitalize()}")
if "test_accuracy" in metadata:
    st.metric("Test accuracy", f"{metadata['test_accuracy']:.1%}")
    st.metric("Test F1", f"{metadata['test_f1']:.3f}")
if "test_r2" in metadata:
    st.metric("Test R2", f"{metadata['test_r2']:.3f}")
    st.metric("Test RMSE", f"{metadata['test_rmse']:.3f}")

st.divider()
st.subheader("Try a prediction")

input_values = {}
with st.form("predict_form"):
    for feature in metadata["numeric_features"]:
        input_values[feature] = st.number_input(feature, value=0.0)
    for feature in metadata["categorical_features"]:
        options = metadata["categorical_options"].get(feature, [])
        input_values[feature] = st.selectbox(feature, options) if options else st.text_input(feature)
    submitted = st.form_submit_button("Predict")

if submitted:
    result = predict(model, metadata, input_values)
    shown_prediction = (
        round(result["prediction"], 2)
        if isinstance(result["prediction"], float)
        else result["prediction"]
    )
    st.success(f"Prediction: **{shown_prediction}**")
    if "confidence" in result:
        st.caption(f"Model confidence: {result['confidence']:.1%}")
