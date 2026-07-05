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

from cloudpulse.dashboard import load_data


st.title("Overview")
df = load_data()

users = sorted(df["User_ID"].unique().tolist())
workloads = sorted(df["Workload_Type"].unique().tolist())

selected_users = st.multiselect("User filter", users, default=users)
selected_workloads = st.multiselect("Workload filter", workloads, default=workloads)

filtered = df[df["User_ID"].isin(selected_users) & df["Workload_Type"].isin(selected_workloads)]

col1, col2, col3 = st.columns(3)
col1.metric("Filtered Rows", len(filtered))
col2.metric("Anomalies", int(filtered["Anomaly_Label"].sum()))
col3.metric("Anomaly Rate", f"{filtered['Anomaly_Label'].mean() * 100:.2f}%")

anomaly_by_user = (
    filtered.groupby("User_ID", as_index=False)["Anomaly_Label"]
    .mean()
    .rename(columns={"Anomaly_Label": "AnomalyRate"})
)
fig_user = px.bar(
    anomaly_by_user,
    x="User_ID",
    y="AnomalyRate",
    title="Anomaly Rate by User",
)
st.plotly_chart(fig_user, use_container_width=True)

workload_mix = filtered["Workload_Type"].value_counts().rename_axis("Workload").reset_index(name="Count")
fig_workload = px.pie(workload_mix, names="Workload", values="Count", title="Workload Distribution")
st.plotly_chart(fig_workload, use_container_width=True)

st.subheader("Workload x User anomaly heatmap")
pivot = (
    filtered.pivot_table(
        values="Anomaly_Label",
        index="User_ID",
        columns="Workload_Type",
        aggfunc="mean",
        fill_value=0,
    )
    .reset_index()
    .melt(id_vars="User_ID", var_name="Workload_Type", value_name="AnomalyRate")
)
fig_heat = px.density_heatmap(pivot, x="Workload_Type", y="User_ID", z="AnomalyRate")
st.plotly_chart(fig_heat, use_container_width=True)
