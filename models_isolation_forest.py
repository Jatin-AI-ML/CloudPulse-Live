from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from cloudpulse.config import DEFAULT_IF_CONTAMINATION, DEFAULT_IF_N_ESTIMATORS, RANDOM_STATE
from cloudpulse.evaluation import best_threshold_from_pr


@dataclass
class IFArtifacts:
    model: IsolationForest
    threshold: float
    feature_columns: list[str]


def train_isolation_forest(
    train_x: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    feature_columns: list[str],
    contamination: float = DEFAULT_IF_CONTAMINATION,
    n_estimators: int = DEFAULT_IF_N_ESTIMATORS,
) -> IFArtifacts:
    model = IsolationForest(
        contamination=contamination,
        random_state=RANDOM_STATE,
        n_estimators=n_estimators,
        max_samples="auto",
        n_jobs=-1,
    )
    model.fit(train_x)
    val_scores = anomaly_scores(model, val_x)
    threshold = best_threshold_from_pr(val_y, val_scores)
    return IFArtifacts(model=model, threshold=threshold, feature_columns=feature_columns)


def anomaly_scores(model: IsolationForest, x_data: np.ndarray) -> np.ndarray:
    # IsolationForest decision_function returns larger values for normal points.
    return -model.decision_function(x_data)


def predict_from_scores(scores: np.ndarray, threshold: float) -> np.ndarray:
    return (scores >= threshold).astype(int)


def save_iforest(artifacts: IFArtifacts, path: Path | str) -> None:
    payload = {
        "model": artifacts.model,
        "threshold": artifacts.threshold,
        "feature_columns": artifacts.feature_columns,
    }
    joblib.dump(payload, path)


def load_iforest(path: Path | str) -> IFArtifacts:
    payload = joblib.load(path)
    return IFArtifacts(
        model=payload["model"],
        threshold=float(payload["threshold"]),
        feature_columns=list(payload["feature_columns"]),
    )
