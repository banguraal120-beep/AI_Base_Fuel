import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import autokeras as ak

# UI/UX Configuration
st.set_page_config(page_title="Petrol Price Predictor", page_icon="⛽", layout="wide")

# Custom CSS for a unique look
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    # Load the exported Autokeras model and the scaler
    model = tf.keras.models.load_model("petrol_model_final.keras", custom_objects=ak.CUSTOM_OBJECTS)
    scaler = joblib.load("min_max_scaler.pkl")
    return model, scaler

try:
    model, scaler = load_assets()
    st.title("⛽ Petrol Price Forecasting AI")
    st.subheader("Professional Weekly Price Prediction")

    st.info("Instructions: Upload a CSV with the most recent 100 weekly price points to generate a forecast.")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        if st.button("Run Prediction Engine"):
            with st.spinner('Analyzing market trends...'):
                # Preprocessing
                # Assuming the CSV has a column 'Petrol'
                raw_values = data['Petrol'].values[-100:].reshape(-1, 1)
                scaled_data = scaler.transform(raw_values)
                input_seq = scaled_data.reshape(1, 100)

                # Inference
                prediction_scaled = model.predict(input_seq)
                prediction_final = scaler.inverse_transform(prediction_scaled)

                st.metric(label="Next Week's Estimated Price", value=f"${prediction_final[0][0]:.2f}")
                st.success("Forecast generated successfully.")
except Exception as e:
    st.error(f"Error loading assets: {e}. Make sure 'petrol_model_final.keras' and 'min_max_scaler.pkl' are in the same folder.")
