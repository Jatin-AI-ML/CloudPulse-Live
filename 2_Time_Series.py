from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cloudpulse.dashboard import load_data, score_with_saved_models


st.title("Time Series")
raw_df = load_data()
df = score_with_saved_models(raw_df)

selected_user = st.selectbox("Select user", sorted(df["User_ID"].unique()))
metric = st.selectbox("Select metric", ["CPU_Usage", "Memory_Usage", "Disk_IO", "Network_IO"])
show_ground_truth = st.toggle("Show ground-truth anomalies", value=True)
show_model_pred = st.toggle("Show model anomalies (supervised best)", value=True)

user_df = df[df["User_ID"] == selected_user].sort_values("Timestamp")
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=user_df["Timestamp"],
        y=user_df[metric],
        mode="lines",
        name=metric,
    )
)

if show_ground_truth:
    gt = user_df[user_df["Anomaly_Label"] == 1]
    fig.add_trace(
        go.Scatter(
            x=gt["Timestamp"],
            y=gt[metric],
            mode="markers",
            name="Ground truth anomaly",
            marker={"size": 8, "symbol": "diamond"},
        )
    )

if show_model_pred:
    pred = user_df[user_df["clf_pred"] == 1]
    fig.add_trace(
        go.Scatter(
            x=pred["Timestamp"],
            y=pred[metric],
            mode="markers",
            name="Predicted anomaly",
            marker={"size": 7, "symbol": "x"},
        )
    )

fig.update_layout(height=520, xaxis_title="Timestamp", yaxis_title=metric)
st.plotly_chart(fig, use_container_width=True)
