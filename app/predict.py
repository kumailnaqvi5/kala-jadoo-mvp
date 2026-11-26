"""
Glue code: loads whatever model the pipeline scripts last saved, and exposes
a single predict() function the app calls. This is the "socket" the real
model plugs into — nothing here needs to change on competition day.
"""

import json
import os

import joblib

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")
METADATA_PATH = os.path.join(MODEL_DIR, "metadata.json")


def model_is_ready() -> bool:
    return os.path.exists(MODEL_PATH) and os.path.exists(METADATA_PATH)


def load_metadata() -> dict:
    with open(METADATA_PATH) as f:
        return json.load(f)


def load_model():
    return joblib.load(MODEL_PATH)


def predict(model, metadata: dict, input_values: dict):
    """input_values: {feature_name: value} for every feature in metadata['feature_names']"""
    import pandas as pd

    row = pd.DataFrame([input_values])[metadata["feature_names"]]
    prediction = model.predict(row)[0]

    result = {"prediction": prediction}
    if metadata["task_type"] == "classification" and hasattr(model, "predict_proba"):
        proba = model.predict_proba(row)[0]
        result["confidence"] = float(max(proba))
    return result
