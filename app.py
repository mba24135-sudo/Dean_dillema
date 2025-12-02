
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

# --- Page Config ---
st.set_page_config(
    page_title="Placement Predictor",
    page_icon="🎓",
    layout="centered"
)

# --- Load Assets ---
@st.cache_resource
def load_assets():
    if os.path.exists('placement_model.pkl') and os.path.exists('scaler.pkl') and os.path.exists('feature_columns.json'):
        model = joblib.load('placement_model.pkl')
        scaler = joblib.load('scaler.pkl')
        features = json.load(open('feature_columns.json'))
        return model, scaler, features
    return None, None, None

model, scaler, feature_cols = load_assets()

if not model:
    st.error("⚠️ Model files missing. Please ensure .pkl and .json files are in the directory.")
    st.stop()

# --- Header ---
st.title("🎓 Student Placement Predictor")
st.markdown("Enter student details below to predict the **probability of placement**.")
st.markdown("---")

# --- User Input Form ---
def user_input_features():
    # Create dictionary to hold inputs
    data = {}

    # Numeric Inputs
    col1, col2 = st.columns(2)
    with col1:
        data['SSC_P'] = st.number_input("SSC Percentage (10th)", min_value=0.0, max_value=100.0, value=67.0)
        data['HSC_P'] = st.number_input("HSC Percentage (12th)", min_value=0.0, max_value=100.0, value=65.0)
        data['Degree_P'] = st.number_input("Degree Percentage", min_value=0.0, max_value=100.0, value=63.0)
        
    with col2:
        data['Etest_P'] = st.number_input("Employability Test %", min_value=0.0, max_value=100.0, value=80.0)
        data['MBA_P'] = st.number_input("MBA Percentage", min_value=0.0, max_value=100.0, value=60.0)
        
    st.markdown("### Categorical Details")
    col3, col4 = st.columns(2)
    
    with col3:
        gender = st.selectbox("Gender", ["Male", "Female"])
        data['Gender'] = 0 if gender == 'Male' else 1
        
        workex = st.selectbox("Work Experience", ["No", "Yes"])
        data['Workex'] = 0 if workex == 'No' else 1
        
    with col4:
        spec = st.selectbox("Specialisation", ["Mkt&HR", "Mkt&Fin"])
        data['Specialisation'] = 0 if spec == 'Mkt&HR' else 1

    # Create DataFrame ensuring correct order
    df_input = pd.DataFrame([data])
    
    # Reorder columns to match training data
    # (If columns are missing, fill with 0 - safeguard)
    for col in feature_cols:
        if col not in df_input.columns:
            df_input[col] = 0
    df_input = df_input[feature_cols]
    
    return df_input

input_df = user_input_features()

# --- Prediction Logic ---
if st.button("🚀 Predict Placement Status", type="primary"):
    # Scale the input
    input_scaled = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]
    
    st.markdown("---")
    st.subheader("Prediction Result")
    
    if prediction == 1:
        st.success(f"### ✅ Likely to be Placed")
        st.metric("Placement Probability", f"{probability*100:.1f}%")
        st.balloons()
    else:
        st.error(f"### ❌ Less Likely to be Placed")
        st.metric("Placement Probability", f"{probability*100:.1f}%")
        st.info("Tip: Improving test scores and gaining work experience can increase chances.")

