from __future__ import annotations

from pathlib import Path

import pandas as pd

from cloudpulse.config import (
    LABEL_COL,
    NUMERIC_COLUMNS,
    TIMESTAMP_COL,
    USER_COL,
    WORKLOAD_COL,
)


REQUIRED_COLUMNS = [
    TIMESTAMP_COL,
    *NUMERIC_COLUMNS,
    WORKLOAD_COL,
    USER_COL,
    LABEL_COL,
]


def load_cloud_data(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
    if df[TIMESTAMP_COL].isna().any():
        raise ValueError("Some timestamps could not be parsed.")

    df[LABEL_COL] = df[LABEL_COL].astype(int)
    for metric in NUMERIC_COLUMNS:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")

    if df[NUMERIC_COLUMNS].isna().any().any():
        raise ValueError("Numeric metric columns contain missing or invalid values.")

    df = df.sort_values([USER_COL, TIMESTAMP_COL]).reset_index(drop=True)
    return add_time_features(df)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output["Hour"] = output[TIMESTAMP_COL].dt.hour
    output["Minute"] = output[TIMESTAMP_COL].dt.minute
    output["DayOfWeek"] = output[TIMESTAMP_COL].dt.dayofweek
    output["IsWeekend"] = (output["DayOfWeek"] >= 5).astype(int)
    return output


def dataset_profile(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "time_start": df[TIMESTAMP_COL].min().isoformat(),
        "time_end": df[TIMESTAMP_COL].max().isoformat(),
        "unique_users": int(df[USER_COL].nunique()),
        "workloads": sorted(df[WORKLOAD_COL].unique().tolist()),
        "anomaly_rate": float(df[LABEL_COL].mean()),
    }
