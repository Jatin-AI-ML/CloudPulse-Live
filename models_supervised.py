from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from cloudpulse.config import DEFAULT_CLF_N_ESTIMATORS, RANDOM_STATE


@dataclass
class ClassifierArtifacts:
    model: RandomForestClassifier
    feature_columns: list[str]
    scaled_feature_columns: list[str]


def train_supervised_classifier(
    train_x: np.ndarray,
    train_y: np.ndarray,
    feature_columns: list[str],
    n_estimators: int = DEFAULT_CLF_N_ESTIMATORS,
) -> ClassifierArtifacts:
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(train_x, train_y)
    scaled_columns = [f"scaled_{column}" for column in feature_columns]
    return ClassifierArtifacts(
        model=model,
        feature_columns=feature_columns,
        scaled_feature_columns=scaled_columns,
    )


def predict_classifier(model: RandomForestClassifier, x_data: np.ndarray) -> np.ndarray:
    return model.predict(x_data).astype(int)


def predict_proba_anomaly(model: RandomForestClassifier, x_data: np.ndarray) -> np.ndarray:
    return model.predict_proba(x_data)[:, 1]


def save_classifier(artifacts: ClassifierArtifacts, path: Path | str) -> None:
    joblib.dump(
        {
            "model": artifacts.model,
            "feature_columns": artifacts.feature_columns,
            "scaled_feature_columns": artifacts.scaled_feature_columns,
        },
        path,
    )


def load_classifier(path: Path | str) -> ClassifierArtifacts:
    payload = joblib.load(path)
    return ClassifierArtifacts(
        model=payload["model"],
        feature_columns=list(payload["feature_columns"]),
        scaled_feature_columns=list(payload["scaled_feature_columns"]),
    )
