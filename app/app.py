"""
The demo app judges will click through. It reads whatever model + metadata
pipelines/*.py last saved into models/, and builds an input form automatically
from the feature names — so the FUNCTIONAL part of this file does NOT need to
change on competition day, no matter what the real dataset's columns are.

The 3D hero + theming below are purely cosmetic and sit on top of that same
functional flow — if anything about the visuals misbehaves, the prediction
form still works on its own.

Run with:  streamlit run app/app.py
"""

import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

sys.path.append(str(Path(__file__).parent))
from predict import load_metadata, load_model, model_is_ready, predict

ASSETS_DIR = Path(__file__).parent / "assets"

st.set_page_config(page_title="Kala Jadoo Developers — ML MVP", page_icon="✨", layout="centered")

# ---------------------------------------------------------------------------
# BRAND THEME — dark canvas, vibrant multi-color gradient system (violet /
# magenta / cyan / amber) for borders, text, and glow. Swap the hexes for an
# exact UET Lahore brand palette later if you get one.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

    :root {
        --bg: #05060a;
        --violet: #8b5cf6;
        --magenta: #ec4899;
        --cyan: #22d3ee;
        --amber: #fbbf24;
        --ink: #f5f3ff;
        --muted: #a3a8c3;
        --grad: linear-gradient(135deg, var(--violet), var(--magenta) 50%, var(--cyan));
    }

    .stApp {
        background: var(--bg);
        font-family: 'Inter', sans-serif;
        color: var(--ink);
        position: relative;
        overflow-x: hidden;
    }
    #MainMenu, footer { visibility: hidden; }

    /* Drifting color blobs behind everything — vibrant but blurred, so text stays readable */
    .glow-blob {
        position: fixed; border-radius: 50%; filter: blur(90px); z-index: 0; pointer-events: none;
    }
    .glow-blob.b1 { width: 420px; height: 420px; top: -120px; left: -100px; background: var(--violet); opacity: 0.35; animation: float1 16s ease-in-out infinite; }
    .glow-blob.b2 { width: 380px; height: 380px; top: 30%; right: -140px; background: var(--magenta); opacity: 0.3; animation: float2 20s ease-in-out infinite; }
    .glow-blob.b3 { width: 360px; height: 360px; bottom: -140px; left: 20%; background: var(--cyan); opacity: 0.28; animation: float3 18s ease-in-out infinite; }
    @keyframes float1 { 0%,100% { transform: translate(0,0); } 50% { transform: translate(60px, 40px); } }
    @keyframes float2 { 0%,100% { transform: translate(0,0); } 50% { transform: translate(-50px, 60px); } }
    @keyframes float3 { 0%,100% { transform: translate(0,0); } 50% { transform: translate(40px, -50px); } }

    .stApp > header, .stApp [data-testid="stAppViewContainer"], .block-container { position: relative; z-index: 1; }

    h1, h2, h3, h4 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: var(--ink) !important;
        font-weight: 700 !important;
        letter-spacing: 0.3px;
    }
    h3 {
        background: var(--grad);
        -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
    }

    /* Gradient-border glass cards via double background (padding-box + border-box) */
    .brand-card, div[data-testid="stForm"], div[data-testid="stMetric"] {
        background:
            linear-gradient(rgba(10,8,20,0.75), rgba(10,8,20,0.75)) padding-box,
            var(--grad) border-box;
        border: 1px solid transparent;
        border-radius: 16px;
        backdrop-filter: blur(12px);
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    .brand-card { padding: 1.3rem 1.5rem; margin-bottom: 1rem; }
    .brand-card:hover, div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 30px rgba(139, 92, 246, 0.25);
    }
    div[data-testid="stMetric"] { padding: 0.6rem 0.9rem; }
    div[data-testid="stMetricLabel"] { color: var(--cyan) !important; }

    div[data-testid="stForm"] { padding: 1.6rem 1.6rem 1.2rem; }

    /* Numbered gradient badge in front of every input row, so the form reads as
       a designed sequence rather than a plain stacked list */
    div[data-testid="stForm"] { counter-reset: field; }
    div[data-testid="stForm"] div[data-testid="stNumberInput"],
    div[data-testid="stForm"] div[data-testid="stSelectbox"],
    div[data-testid="stForm"] div[data-testid="stTextInput"] {
        counter-increment: field;
        position: relative;
        padding-left: 2.6rem;
        margin-bottom: 1.1rem;
        transition: transform 0.2s ease;
    }
    div[data-testid="stForm"] div[data-testid="stNumberInput"]:hover,
    div[data-testid="stForm"] div[data-testid="stSelectbox"]:hover,
    div[data-testid="stForm"] div[data-testid="stTextInput"]:hover {
        transform: translateX(3px);
    }
    div[data-testid="stForm"] div[data-testid="stNumberInput"]::before,
    div[data-testid="stForm"] div[data-testid="stSelectbox"]::before,
    div[data-testid="stForm"] div[data-testid="stTextInput"]::before {
        content: counter(field);
        position: absolute; left: 0; top: 50%; transform: translateY(-50%);
        width: 1.8rem; height: 1.8rem; border-radius: 50%;
        background: var(--grad);
        color: #0a0612; font-weight: 700; font-size: 0.8rem;
        display: flex; align-items: center; justify-content: center;
        box-shadow: 0 0 14px rgba(236, 72, 153, 0.45);
    }

    .stButton button, .stFormSubmitButton button {
        background: var(--grad);
        background-size: 200% 200%;
        color: #0a0612;
        font-weight: 700;
        border: none;
        border-radius: 10px;
        padding: 0.55rem 1.6rem;
        transition: transform 0.15s ease, box-shadow 0.15s ease, background-position 0.4s ease;
    }
    .stButton button:hover, .stFormSubmitButton button:hover {
        transform: translateY(-1px) scale(1.03);
        box-shadow: 0 8px 26px rgba(236, 72, 153, 0.45);
        background-position: 100% 50%;
        color: #0a0612;
    }
    .stButton button:active, .stFormSubmitButton button:active {
        transform: scale(0.97);
    }

    /* Custom result reveal replaces the default flat st.success box */
    .result-card {
        background: var(--grad);
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-top: 0.6rem;
        box-shadow: 0 12px 36px rgba(139, 92, 246, 0.35);
        animation: pop 0.35s ease-out;
    }
    .result-card .label { color: #0a0612; font-size: 0.85rem; font-weight: 600; letter-spacing: 1px; text-transform: uppercase; opacity: 0.75; }
    .result-card .value { color: #0a0612; font-size: clamp(1.8rem, 4vw, 2.6rem); font-weight: 700; font-family: 'Space Grotesk', sans-serif; }
    @keyframes pop { from { transform: scale(0.92); opacity: 0; } to { transform: scale(1); opacity: 1; } }
    </style>
    <div class="glow-blob b1"></div>
    <div class="glow-blob b2"></div>
    <div class="glow-blob b3"></div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 3D HERO — lightweight Three.js scene (capped particle count + pixel ratio,
# pauses when tab is hidden) so it stays usable on modest laptops.
# ---------------------------------------------------------------------------
components.html((ASSETS_DIR / "hero_3d.html").read_text(), height=320, scrolling=False)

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

st.markdown('<div class="brand-card">', unsafe_allow_html=True)
st.subheader(f"Task type: {metadata['task_type'].capitalize()}")
cols = st.columns(2)
if "test_accuracy" in metadata:
    cols[0].metric("Test accuracy", f"{metadata['test_accuracy']:.1%}")
    cols[1].metric("Test F1", f"{metadata['test_f1']:.3f}")
if "test_r2" in metadata:
    cols[0].metric("Test R2", f"{metadata['test_r2']:.3f}")
    cols[1].metric("Test RMSE", f"{metadata['test_rmse']:.3f}")
st.markdown("</div>", unsafe_allow_html=True)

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
    confidence_line = (
        f"<div style='color:#0a0612; opacity:0.75; margin-top:0.3rem;'>Model confidence: {result['confidence']:.1%}</div>"
        if "confidence" in result
        else ""
    )
    st.markdown(
        f"""
        <div class="result-card">
            <div class="label">Prediction</div>
            <div class="value">{shown_prediction}</div>
            {confidence_line}
        </div>
        """,
        unsafe_allow_html=True,
    )
