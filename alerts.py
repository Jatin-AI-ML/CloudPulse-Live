from __future__ import annotations

import pandas as pd

from cloudpulse.config import USER_COL


def generate_alerts(
    df: pd.DataFrame,
    clf_pred: pd.Series | None = None,
    if_scores: pd.Series | None = None,
    lstm_scores: pd.Series | None = None,
    if_threshold: float | None = None,
    lstm_threshold: float | None = None,
    cpu_threshold: float = 85.0,
    min_gap_minutes: int = 3,
) -> pd.DataFrame:
    alerts: list[dict] = []
    clf_series = clf_pred if clf_pred is not None else pd.Series(0, index=df.index)
    if_series = if_scores if if_scores is not None else pd.Series(0.0, index=df.index)
    lstm_series = lstm_scores if lstm_scores is not None else pd.Series(0.0, index=df.index)

    for row in df.itertuples():
        reasons: list[str] = []
        if int(clf_series.get(row.Index, 0)) == 1:
            reasons.append("SupervisedClassifier")
        if if_threshold is not None and if_series.get(row.Index, 0.0) >= if_threshold:
            reasons.append("IsolationForest")
        if lstm_threshold is not None and lstm_series.get(row.Index, 0.0) >= lstm_threshold:
            reasons.append("LSTM")
        if row.CPU_Usage >= cpu_threshold:
            reasons.append("CPUThreshold")

        if reasons:
            alerts.append(
                {
                    "Timestamp": row.Timestamp,
                    "User_ID": getattr(row, USER_COL),
                    "CPU_Usage": row.CPU_Usage,
                    "Reason": ",".join(reasons),
                    "Severity": (
                        "high"
                        if "SupervisedClassifier" in reasons or "LSTM" in reasons or row.CPU_Usage >= 90
                        else "medium"
                    ),
                }
            )

    if not alerts:
        return pd.DataFrame(columns=["Timestamp", "User_ID", "CPU_Usage", "Reason", "Severity"])

    alerts_df = pd.DataFrame(alerts).sort_values(["User_ID", "Timestamp"]).reset_index(drop=True)
    return deduplicate_alerts(alerts_df, min_gap_minutes=min_gap_minutes)


def deduplicate_alerts(alerts_df: pd.DataFrame, min_gap_minutes: int = 3) -> pd.DataFrame:
    if alerts_df.empty:
        return alerts_df

    kept_rows = []
    for _, group in alerts_df.groupby("User_ID", sort=False):
        last_time = None
        for row in group.itertuples():
            if last_time is None or (row.Timestamp - last_time).total_seconds() >= min_gap_minutes * 60:
                kept_rows.append(row.Index)
                last_time = row.Timestamp
    return alerts_df.loc[kept_rows].reset_index(drop=True)
