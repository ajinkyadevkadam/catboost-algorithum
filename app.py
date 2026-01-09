
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Seismic Parameter Prediction – CatBoost",
    layout="wide"
)

st.title("🏗️ Seismic Parameter Prediction System")
st.markdown("**Based on trained CatBoost models (No retraining involved)**")

# =========================================================
# MODEL DIRECTORY
# =========================================================
MODEL_DIR = r"E:\New folder\saved_models\basic_catboost"

# =========================================================
# FEATURES & TARGETS (EXACT SAME AS TRAINING)
# =========================================================
feature_cols = [
    "No of Storey",
    "Storey Height (m)",
    "Total Height (m)",
    "Dimension Along X",
    "Dimension Along Y",
    "GF Area (SQM)",
    "Total Area (SQM)",
    "Column Stiffness in X",
    "Column Stiffness in Y",
    "No of Columns X",
    "No of Columns Y",
    "Column Dimension in X",
    "Column Dimension in Y",
    "Beam Depth",
    "Beam Width",
    "Time Period Along X",
    "Time Period Along Y",
    "Seismic Zone Factor Value",
    "Soil Type",
    "Importance Factor"
]

target_cols = [
    "Base Shear Along X",
    "Base Shear Along Y",
    "Max Lateral Loads to Story (KN)",
    "Max Displacement X (mm)",
    "Max Displacement Y (mm)",
    "Interstory Drift Ratio Max X in microns",
    "Interstory Drift Ratio Max Y in microns"
]

# =========================================================
# LOAD MODELS (ONCE)
# =========================================================
@st.cache_resource
def load_models():
    models = {}
    for col in target_cols:
        model_path = os.path.join(MODEL_DIR, f"basic_catboost_{col}.pkl")
        models[col] = joblib.load(model_path)
    return models

models = load_models()

# =========================================================
# INPUT FORM
# =========================================================
st.subheader("🔢 Enter Building & Seismic Parameters")

with st.form("input_form"):
    inputs = {}
    cols = st.columns(3)

    for i, feature in enumerate(feature_cols):
        with cols[i % 3]:
            inputs[feature] = st.number_input(
                feature,
                value=0.0,
                format="%.4f"
            )

    submitted = st.form_submit_button("🚀 Predict Seismic Parameters")

# =========================================================
# PREDICTION
# =========================================================
if submitted:
    input_df = pd.DataFrame([inputs])

    st.subheader("📊 Predicted Seismic Outputs")

    results = {}

    for col in target_cols:
        pred = models[col].predict(input_df)[0]
        results[col] = pred

    result_df = pd.DataFrame.from_dict(
        results, orient="index", columns=["Predicted Value"]
    )

    st.table(result_df.style.format("{:.4f}"))

    st.success("✅ Prediction completed using trained CatBoost models")
