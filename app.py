from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_preprocessing import load_and_prepare_data
from src.predict import predict_ad


MODEL_PATH = Path("models/ad_performance_model.joblib")
DATA_PATH = Path("data.csv")


st.set_page_config(page_title="Ad Performance Predictor", layout="wide")
st.title("Digital Ad Performance Predictor")

if not MODEL_PATH.exists():
    st.warning("Train the model first: `python -m src.train_model`")
    st.stop()

data = load_and_prepare_data(DATA_PATH)

left, right = st.columns([1, 1])
with left:
    st.subheader("Campaign Inputs")
    age = st.selectbox("Audience age", sorted(data["age"].unique()))
    gender = st.selectbox("Gender", sorted(data["gender"].unique()))
    interest1 = st.number_input("Interest 1", min_value=0.0, value=float(data["interest1"].median()))
    interest2 = st.number_input("Interest 2", min_value=0.0, value=float(data["interest2"].median()))
    interest3 = st.number_input("Interest 3", min_value=0.0, value=float(data["interest3"].median()))
    spent = st.number_input("Planned spend", min_value=0.0, value=float(data["spent"].median()))
    submitted = st.button("Predict Performance", type="primary")

with right:
    st.subheader("Prediction")
    if submitted:
        prediction = predict_ad(age, gender, interest1, interest2, interest3, spent, MODEL_PATH)
        col1, col2, col3 = st.columns(3)
        col1.metric("CTR", f"{prediction['ctr_percent']:.3f}%")
        col2.metric("Conversion rate", f"{prediction['conversion_rate_percent']:.4f}%")
        col3.metric("Score", f"{prediction['performance_score']:.1f}", prediction["performance_label"])
    else:
        st.info("Enter campaign settings and run a prediction.")

st.divider()
summary = pd.DataFrame(
    {
        "Metric": ["Rows used", "Average CTR", "Average conversion rate", "Average spend"],
        "Value": [
            f"{len(data):,}",
            f"{data['ctr'].mean() * 100:.3f}%",
            f"{data['conversion_rate'].mean() * 100:.4f}%",
            f"{data['spent'].mean():.2f}",
        ],
    }
)
st.dataframe(summary, hide_index=True, use_container_width=True)
