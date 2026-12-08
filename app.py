import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Water Quality Prediction and Analysis", page_icon="💧", layout="centered")

# Load the saved Random Forest pipeline
@st.cache_resource
def load_model():
    m = joblib.load("best_water_potability_model.joblib")
    imputer = m.named_steps.get("imputer")
    if imputer is not None and not hasattr(imputer, "_fill_dtype"):
        imputer._fill_dtype = imputer.statistics_.dtype
    return m

model = load_model()

st.title("💧 Water Quality Prediction and Analysis")
st.write("Enter water quality measurements below to run an early ML screening check.")

# Input fields arranged in two columns
col1, col2 = st.columns(2)

with col1:
    ph = st.number_input("pH (0 - 14)", min_value=0.0, max_value=14.0, value=7.1, step=0.1)
    hardness = st.number_input("Hardness (mg/L)", min_value=0.0, max_value=500.0, value=195.0, step=1.0)
    solids = st.number_input("Solids / TDS (ppm)", min_value=0.0, max_value=70000.0, value=20500.0, step=100.0)
    chloramines = st.number_input("Chloramines (ppm)", min_value=0.0, max_value=20.0, value=7.0, step=0.1)
    sulfate = st.number_input("Sulfate (mg/L)", min_value=0.0, max_value=600.0, value=330.0, step=1.0)

with col2:
    conductivity = st.number_input("Conductivity (μS/cm)", min_value=0.0, max_value=1000.0, value=420.0, step=1.0)
    organic_carbon = st.number_input("Organic Carbon (ppm)", min_value=0.0, max_value=40.0, value=14.0, step=0.1)
    trihalomethanes = st.number_input("Trihalomethanes (μg/L)", min_value=0.0, max_value=150.0, value=66.0, step=1.0)
    turbidity = st.number_input("Turbidity (NTU)", min_value=0.0, max_value=10.0, value=3.9, step=0.1)

if st.button("Predict Potability", type="primary"):
    input_df = pd.DataFrame([{
        "ph": ph,
        "hardness": hardness,
        "solids": solids,
        "chloramines": chloramines,
        "sulfate": sulfate,
        "conductivity": conductivity,
        "organic_carbon": organic_carbon,
        "trihalomethanes": trihalomethanes,
        "turbidity": turbidity
    }])

    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]

    if pred == 1:
        st.success(f"**Prediction: Potable (1)** — Confidence: {proba[1]:.2%}")
    else:
        st.error(f"**Prediction: Not Potable (0)** — Confidence: {proba[0]:.2%}")

    st.caption(
        f"Probabilities — Not Potable (0): {proba[0]:.2%} | Potable (1): {proba[1]:.2%}"
    )

st.divider()
st.caption("Disclaimer: For educational screening only. Does not replace official laboratory water testing.")