from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cloudpulse.dashboard import load_data, load_saved_artifacts, score_with_saved_models
from cloudpulse.evaluation import compute_binary_metrics


st.title("Models")
raw_df = load_data()
df = score_with_saved_models(raw_df)
artifacts = load_saved_artifacts()

if not artifacts:
    st.info("No trained artifacts found. Run `python scripts/train_models.py` to activate this page.")
    st.stop()

model_options = ["Supervised (Best)", "Isolation Forest", "LSTM", "Ensemble OR", "Ensemble AND"]
model_choice = st.radio("Model view", model_options, horizontal=True)

if model_choice == "Supervised (Best)":
    score_col = "clf_score"
    pred = df["clf_pred"].astype(int)
    threshold = None
elif model_choice == "Isolation Forest":
    default_threshold = float(artifacts["iforest"].threshold)
    threshold = st.slider("IF threshold", 0.0, float(df["if_score"].max()), default_threshold)
    pred = (df["if_score"] >= threshold).astype(int)
    score_col = "if_score"
elif model_choice == "LSTM":
    default_threshold = float(artifacts["lstm_metadata"]["threshold"])
    threshold = st.slider("LSTM threshold", 0.0, float(df["lstm_score"].max() + 1e-6), default_threshold)
    pred = (df["lstm_score"] >= threshold).astype(int)
    score_col = "lstm_score"
elif model_choice == "Ensemble OR":
    pred = df["ensemble_pred_or"].astype(int)
    threshold = None
    score_col = "if_score"
else:
    pred = df["ensemble_pred_and"].astype(int)
    threshold = None
    score_col = "if_score"

metrics = compute_binary_metrics(df["Anomaly_Label"].to_numpy(), pred.to_numpy())
col1, col2, col3, col4 = st.columns(4)
col1.metric("Precision", f"{metrics['precision']:.3f}")
col2.metric("Recall", f"{metrics['recall']:.3f}")
col3.metric("F1", f"{metrics['f1_score']:.3f}")
col4.metric("False Positive Rate", f"{metrics['false_positive_rate']:.3f}")

if threshold is not None:
    st.caption(f"Current threshold: {threshold:.5f}")

fig = px.histogram(
    df,
    x=score_col,
    color="Anomaly_Label",
    marginal="box",
    barmode="overlay",
    nbins=80,
    title=f"{model_choice} score distribution",
)
st.plotly_chart(fig, use_container_width=True)
