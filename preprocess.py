from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.preprocessing import RobustScaler

from cloudpulse.config import LABEL_COL, USER_COL


@dataclass
class DataSplits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def split_by_user_time(
    df: pd.DataFrame,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    user_col: str = USER_COL,
) -> DataSplits:
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, group in df.groupby(user_col, sort=False):
        group = group.sort_values("Timestamp")
        n_rows = len(group)
        train_end = int(n_rows * train_frac)
        val_end = int(n_rows * (train_frac + val_frac))

        train_parts.append(group.iloc[:train_end])
        val_parts.append(group.iloc[train_end:val_end])
        test_parts.append(group.iloc[val_end:])

    train_df = pd.concat(train_parts).sort_values([user_col, "Timestamp"]).reset_index(drop=True)
    val_df = pd.concat(val_parts).sort_values([user_col, "Timestamp"]).reset_index(drop=True)
    test_df = pd.concat(test_parts).sort_values([user_col, "Timestamp"]).reset_index(drop=True)
    return DataSplits(train=train_df, val=val_df, test=test_df)


def fit_scaler(
    train_df: pd.DataFrame,
    feature_columns: list[str],
    normal_only: bool = True,
    label_col: str = LABEL_COL,
) -> RobustScaler:
    source = train_df
    if normal_only:
        source = train_df[train_df[label_col] == 0]

    scaler = RobustScaler()
    scaler.fit(source[feature_columns])
    return scaler


def transform_split(
    split_df: pd.DataFrame,
    scaler: RobustScaler,
    feature_columns: list[str],
    prefix: str = "scaled_",
) -> pd.DataFrame:
    transformed = scaler.transform(split_df[feature_columns])
    transformed_df = pd.DataFrame(
        transformed,
        columns=[f"{prefix}{column}" for column in feature_columns],
        index=split_df.index,
    )
    return pd.concat([split_df.reset_index(drop=True), transformed_df.reset_index(drop=True)], axis=1)
