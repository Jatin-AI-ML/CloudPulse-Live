from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from cloudpulse.config import ARTIFACT_DIR, DATASET_PATH
from cloudpulse.data import dataset_profile, load_cloud_data
from cloudpulse.features import build_feature_frame
from cloudpulse.models_isolation_forest import anomaly_scores, load_iforest, predict_from_scores
from cloudpulse.models_lstm import (
    binary_from_scores,
    create_sequences,
    load_lstm_artifacts,
    reconstruction_scores,
)
from cloudpulse.models_supervised import (
    load_classifier,
    predict_classifier,
    predict_proba_anomaly,
)
from cloudpulse.preprocess import fit_scaler, split_by_user_time, transform_split


@st.cache_data
def load_data() -> pd.DataFrame:
    return load_cloud_data(DATASET_PATH)


@st.cache_resource
def load_saved_artifacts() -> dict:
    iforest_path = ARTIFACT_DIR / "iforest.joblib"
    classifier_path = ARTIFACT_DIR / "classifier.joblib"
    lstm_path = ARTIFACT_DIR / "lstm_autoencoder.keras"
    lstm_meta_path = ARTIFACT_DIR / "lstm_metadata.json"
    scaler_path = ARTIFACT_DIR / "scaler.joblib"

    payload: dict = {}
    if classifier_path.exists():
        payload["classifier"] = load_classifier(classifier_path)
    if iforest_path.exists():
        payload["iforest"] = load_iforest(iforest_path)
    if scaler_path.exists():
        payload["scaler"] = joblib.load(scaler_path)
    if lstm_path.exists() and lstm_meta_path.exists():
        model, metadata = load_lstm_artifacts(lstm_path, lstm_meta_path)
        payload["lstm_model"] = model
        payload["lstm_metadata"] = metadata
    return payload


def get_profile(df: pd.DataFrame) -> dict:
    return dataset_profile(df)


def score_with_saved_models(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["clf_score"] = 0.0
    result["clf_pred"] = 0
    result["if_score"] = 0.0
    result["if_pred"] = 0
    result["lstm_score"] = 0.0
    result["lstm_pred"] = 0

    artifacts = load_saved_artifacts()
    if not artifacts:
        return result

    features, feature_columns = build_feature_frame(df)
    splits = split_by_user_time(pd.concat([df, features], axis=1))
    scaler = artifacts.get("scaler")
    if scaler is None:
        scaler = fit_scaler(splits.train, feature_columns, normal_only=True)

    scaled_all = transform_split(pd.concat([df, features], axis=1), scaler, feature_columns)

    if "classifier" in artifacts:
        classifier = artifacts["classifier"]
        clf_input = scaled_all[classifier.scaled_feature_columns].to_numpy()
        result["clf_score"] = predict_proba_anomaly(classifier.model, clf_input)
        result["clf_pred"] = predict_classifier(classifier.model, clf_input)

    if "iforest" in artifacts:
        iforest = artifacts["iforest"]
        if_input = scaled_all[[f"scaled_{col}" for col in iforest.feature_columns]].to_numpy()
        if_scores = anomaly_scores(iforest.model, if_input)
        result["if_score"] = if_scores
        result["if_pred"] = predict_from_scores(if_scores, iforest.threshold)

    lstm_available = pd.Series(False, index=result.index)
    if "lstm_model" in artifacts and "lstm_metadata" in artifacts:
        metadata = artifacts["lstm_metadata"]
        model = artifacts["lstm_model"]
        window_size = int(metadata["window_size"])
        lstm_features = metadata["scaled_feature_columns"]
        payload = create_sequences(scaled_all, lstm_features, window_size=window_size)
        if len(payload.sequences):
            scores = reconstruction_scores(model, payload.sequences)
            preds = binary_from_scores(scores, float(metadata["threshold"]))
            result.loc[payload.end_row_indices, "lstm_score"] = scores
            result.loc[payload.end_row_indices, "lstm_pred"] = preds
            lstm_available.iloc[payload.end_row_indices] = True

    if lstm_available.any():
        result["ensemble_pred_or"] = (
            (result["if_pred"] == 1) | (result["lstm_pred"] == 1)
        ).astype(int)
        result["ensemble_pred_and"] = np.where(
            lstm_available,
            (result["if_pred"] == 1) & (result["lstm_pred"] == 1),
            result["if_pred"] == 1,
        ).astype(int)
    else:
        result["ensemble_pred_or"] = result["if_pred"].astype(int)
        result["ensemble_pred_and"] = result["if_pred"].astype(int)
    return result


def ensure_artifact_dir() -> Path:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    return ARTIFACT_DIR
