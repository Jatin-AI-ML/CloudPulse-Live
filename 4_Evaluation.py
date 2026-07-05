from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cloudpulse.dashboard import load_data, score_with_saved_models
from cloudpulse.evaluation import compute_binary_metrics, metrics_dataframe


st.title("Evaluation")
raw_df = load_data()
df = score_with_saved_models(raw_df)

model_preds = {
    "Supervised_Best": df["clf_pred"].to_numpy(),
    "IsolationForest": df["if_pred"].to_numpy(),
    "LSTM": df["lstm_pred"].to_numpy(),
    "Ensemble_OR": df["ensemble_pred_or"].to_numpy(),
    "Ensemble_AND": df["ensemble_pred_and"].to_numpy(),
}

metrics = {
    model_name: compute_binary_metrics(df["Anomaly_Label"].to_numpy(), predictions)
    for model_name, predictions in model_preds.items()
}

metrics_df = metrics_dataframe(metrics)
st.dataframe(metrics_df, use_container_width=True)

selected = st.selectbox("Confusion matrix for", list(model_preds.keys()))
cm_data = metrics[selected]
cm_df = pd.DataFrame(
    [[cm_data["tn"], cm_data["fp"]], [cm_data["fn"], cm_data["tp"]]],
    index=["Actual 0", "Actual 1"],
    columns=["Pred 0", "Pred 1"],
)
fig = px.imshow(cm_df, text_auto=True, aspect="auto", title=f"{selected} Confusion Matrix")
st.plotly_chart(fig, use_container_width=True)
