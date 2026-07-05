from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cloudpulse.dashboard import load_data, score_with_saved_models
from cloudpulse.simulation import SpikeConfig, inject_spike


st.title("Spike Lab")
base_df = load_data()

user_id = st.selectbox("User", sorted(base_df["User_ID"].unique()))
user_times = base_df.loc[base_df["User_ID"] == user_id, "Timestamp"]
start_timestamp = st.selectbox("Spike start time", user_times.astype(str).tolist(), index=100)
duration = st.slider("Duration (minutes)", min_value=3, max_value=45, value=10)

cpu_mult = st.slider("CPU multiplier", 1.0, 3.0, 1.9, step=0.1)
memory_mult = st.slider("Memory multiplier", 1.0, 3.0, 1.7, step=0.1)
disk_mult = st.slider("Disk multiplier", 1.0, 3.0, 1.8, step=0.1)
network_mult = st.slider("Network multiplier", 1.0, 3.0, 1.8, step=0.1)

if st.button("Inject spike and evaluate", type="primary"):
    config = SpikeConfig(
        user_id=user_id,
        start_timestamp=pd.Timestamp(start_timestamp),
        duration_minutes=duration,
        cpu_multiplier=cpu_mult,
        memory_multiplier=memory_mult,
        disk_multiplier=disk_mult,
        network_multiplier=network_mult,
    )
    simulated_df, impacted = inject_spike(base_df, config)
    scored = score_with_saved_models(simulated_df)
    if impacted.empty:
        st.error("No rows were impacted. Choose a different start timestamp.")
        st.stop()

    detected = scored.loc[impacted, "clf_pred"].sum()
    detection_rate = detected / len(impacted)
    st.metric("Detection rate inside spike window", f"{detection_rate * 100:.2f}%")

    user_df = scored[scored["User_ID"] == user_id].sort_values("Timestamp")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=user_df["Timestamp"], y=user_df["CPU_Usage"], mode="lines", name="CPU"))

    spike_df = user_df[user_df.get("Simulated_Spike", 0) == 1]
    fig.add_trace(
        go.Scatter(
            x=spike_df["Timestamp"],
            y=spike_df["CPU_Usage"],
            mode="markers",
            name="Injected Spike",
            marker={"size": 9, "symbol": "diamond"},
        )
    )
    pred_df = user_df[user_df["clf_pred"] == 1]
    fig.add_trace(
        go.Scatter(
            x=pred_df["Timestamp"],
            y=pred_df["CPU_Usage"],
            mode="markers",
            name="Predicted anomaly",
            marker={"size": 7, "symbol": "x"},
        )
    )
    st.plotly_chart(fig, use_container_width=True)
