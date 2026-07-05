from __future__ import annotations

import pandas as pd

from cloudpulse.config import NUMERIC_COLUMNS, USER_COL, WORKLOAD_COL

TIME_FEATURES = ["Hour", "Minute", "DayOfWeek", "IsWeekend"]


def build_feature_frame(
    df: pd.DataFrame,
    include_workload_encoding: bool = True,
    include_time_features: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    features = pd.DataFrame(index=df.index)
    for column in NUMERIC_COLUMNS:
        features[f"feat_{column}"] = df[column]

    if include_time_features:
        for column in TIME_FEATURES:
            if column in df.columns:
                features[f"feat_{column}"] = df[column]

    if include_workload_encoding:
        workload_ohe = pd.get_dummies(df[WORKLOAD_COL], prefix="workload", dtype=int)
        features = pd.concat([features, workload_ohe], axis=1)

    return features, features.columns.tolist()


def frame_with_metadata(df: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    output = features.copy()
    output[USER_COL] = df[USER_COL].values
    output["Timestamp"] = df["Timestamp"].values
    output["Anomaly_Label"] = df["Anomaly_Label"].values
    return output
