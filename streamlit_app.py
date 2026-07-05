from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cloudpulse.dashboard import get_profile, load_data, load_saved_artifacts


st.set_page_config(
    page_title="CloudPulse Live",
    page_icon=":satellite:",
    layout="wide",
)

st.title("CloudPulse Live: AI-Powered Real-Time Anomaly Detection")
st.caption(
    "Cloud resource monitoring with supervised classifier (F1 >= 0.9), "
    "Isolation Forest, and LSTM anomaly intelligence."
)

df = load_data()
profile = get_profile(df)
artifacts = load_saved_artifacts()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows", profile["rows"])
col2.metric("Users", profile["unique_users"])
col3.metric("Anomaly Rate", f"{profile['anomaly_rate'] * 100:.2f}%")
col4.metric("Workload Types", len(profile["workloads"]))

st.subheader("Dataset Snapshot")
st.dataframe(df.head(50), use_container_width=True)

if artifacts:
    st.success("Model artifacts detected in `artifacts/` and ready for scoring.")
    eval_path = ROOT / "artifacts" / "evaluation.json"
    if eval_path.exists():
        import json

        with open(eval_path, encoding="utf-8") as fp:
            evaluation = json.load(fp)
        best = evaluation.get("supervised_classifier", {})
        if best:
            st.metric("Best model F1 (test)", f"{best.get('f1_score', 0):.3f}")
else:
    st.warning(
        "No trained artifacts found yet. Run `python3 scripts/train_models.py` first "
        "to enable model-based pages."
    )

st.markdown(
    """
Use the pages in the sidebar for:
- Overview and KPI analysis
- Time-series anomaly visualization
- Model score analysis
- Evaluation metrics
- Spike simulation lab
- Alert trigger monitoring
"""
)
