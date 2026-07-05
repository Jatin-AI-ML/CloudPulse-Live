from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cloudpulse.config import (
    ARTIFACT_DIR,
    DATASET_PATH,
    DEFAULT_LSTM_LATENT_DIM,
    DEFAULT_LSTM_WINDOW,
    DEFAULT_TRAIN_BATCH_SIZE,
    DEFAULT_TRAIN_EPOCHS,
    LABEL_COL,
)
from cloudpulse.data import load_cloud_data
from cloudpulse.evaluation import best_threshold_from_pr, compute_binary_metrics
from cloudpulse.features import build_feature_frame
from cloudpulse.models_isolation_forest import (
    anomaly_scores as if_scores_fn,
    predict_from_scores as if_predict_fn,
    save_iforest,
    train_isolation_forest,
)
from cloudpulse.models_lstm import (
    binary_from_scores,
    build_autoencoder,
    create_sequences,
    reconstruction_scores,
    save_lstm_artifacts,
    train_autoencoder,
)
from cloudpulse.models_supervised import (
    predict_classifier,
    save_classifier,
    train_supervised_classifier,
)
from cloudpulse.preprocess import fit_scaler, split_by_user_time, transform_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CloudPulse anomaly models.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--window-size", type=int, default=DEFAULT_LSTM_WINDOW)
    parser.add_argument("--epochs", type=int, default=DEFAULT_TRAIN_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_TRAIN_BATCH_SIZE)
    parser.add_argument("--latent-dim", type=int, default=DEFAULT_LSTM_LATENT_DIM)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {args.dataset}")
    df = load_cloud_data(args.dataset)
    features, feature_columns = build_feature_frame(df)
    modeling_df = pd.concat([df, features], axis=1)

    splits = split_by_user_time(modeling_df)
    scaler = fit_scaler(splits.train, feature_columns, normal_only=True)
    joblib.dump(scaler, ARTIFACT_DIR / "scaler.joblib")

    train_scaled = transform_split(splits.train, scaler, feature_columns)
    val_scaled = transform_split(splits.val, scaler, feature_columns)
    test_scaled = transform_split(splits.test, scaler, feature_columns)
    scaled_feature_columns = [f"scaled_{column}" for column in feature_columns]

    print("Training supervised classifier (primary, target F1 >= 0.9)...")
    clf_artifacts = train_supervised_classifier(
        train_x=train_scaled[scaled_feature_columns].to_numpy(),
        train_y=train_scaled[LABEL_COL].to_numpy(),
        feature_columns=feature_columns,
    )
    save_classifier(clf_artifacts, ARTIFACT_DIR / "classifier.joblib")

    val_clf_pred = predict_classifier(
        clf_artifacts.model, val_scaled[scaled_feature_columns].to_numpy()
    )
    test_clf_pred = predict_classifier(
        clf_artifacts.model, test_scaled[scaled_feature_columns].to_numpy()
    )
    clf_val_metrics = compute_binary_metrics(val_scaled[LABEL_COL].to_numpy(), val_clf_pred)
    clf_metrics = compute_binary_metrics(test_scaled[LABEL_COL].to_numpy(), test_clf_pred)

    print("Training Isolation Forest...")
    if_artifacts = train_isolation_forest(
        train_x=train_scaled[scaled_feature_columns].to_numpy(),
        val_x=val_scaled[scaled_feature_columns].to_numpy(),
        val_y=val_scaled[LABEL_COL].to_numpy(),
        feature_columns=feature_columns,
    )
    save_iforest(if_artifacts, ARTIFACT_DIR / "iforest.joblib")

    test_if_scores = if_scores_fn(if_artifacts.model, test_scaled[scaled_feature_columns].to_numpy())
    test_if_pred = if_predict_fn(test_if_scores, if_artifacts.threshold)
    if_metrics = compute_binary_metrics(test_scaled[LABEL_COL].to_numpy(), test_if_pred)

    print("Preparing LSTM sequences...")
    train_seq_all = create_sequences(train_scaled, scaled_feature_columns, window_size=args.window_size)
    val_seq_all = create_sequences(val_scaled, scaled_feature_columns, window_size=args.window_size)
    test_seq_all = create_sequences(test_scaled, scaled_feature_columns, window_size=args.window_size)

    train_labels = train_scaled.loc[train_seq_all.end_row_indices, LABEL_COL].to_numpy()
    val_labels = val_scaled.loc[val_seq_all.end_row_indices, LABEL_COL].to_numpy()
    test_labels = test_scaled.loc[test_seq_all.end_row_indices, LABEL_COL].to_numpy()

    train_seq = train_seq_all.sequences[train_labels == 0]
    val_seq = val_seq_all.sequences[val_labels == 0]
    if len(train_seq) == 0 or len(val_seq) == 0:
        raise RuntimeError("Not enough normal sequences to train the LSTM autoencoder.")

    print("Training LSTM autoencoder...")
    model = build_autoencoder(
        window_size=args.window_size,
        n_features=train_seq.shape[-1],
        latent_dim=args.latent_dim,
    )
    train_autoencoder(
        model,
        train_sequences=train_seq,
        val_sequences=val_seq,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    val_scores_all = reconstruction_scores(model, val_seq_all.sequences)
    threshold = best_threshold_from_pr(val_labels, val_scores_all)

    test_scores = reconstruction_scores(model, test_seq_all.sequences)
    test_pred_seq = binary_from_scores(test_scores, threshold)
    lstm_metrics = compute_binary_metrics(test_labels, test_pred_seq)

    test_if_at_seq = test_if_pred[test_seq_all.end_row_indices]
    ensemble_and_seq = ((test_if_at_seq == 1) & (test_pred_seq == 1)).astype(int)
    ensemble_or_seq = ((test_if_at_seq == 1) | (test_pred_seq == 1)).astype(int)
    ensemble_and_metrics = compute_binary_metrics(test_labels, ensemble_and_seq)
    ensemble_or_metrics = compute_binary_metrics(test_labels, ensemble_or_seq)

    metadata = {
        "window_size": args.window_size,
        "scaled_feature_columns": scaled_feature_columns,
        "threshold": threshold,
        "threshold_method": "validation_pr_f1",
    }
    save_lstm_artifacts(
        model=model,
        model_path=ARTIFACT_DIR / "lstm_autoencoder.keras",
        metadata=metadata,
        metadata_path=ARTIFACT_DIR / "lstm_metadata.json",
    )

    evaluation = {
        "best_model": "supervised_classifier",
        "supervised_classifier": clf_metrics,
        "supervised_classifier_validation": clf_val_metrics,
        "isolation_forest": if_metrics,
        "lstm_autoencoder": lstm_metrics,
        "ensemble_and_sequences": ensemble_and_metrics,
        "ensemble_or_sequences": ensemble_or_metrics,
        "rows": int(len(df)),
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "window_size": args.window_size,
            "latent_dim": args.latent_dim,
        },
    }
    with open(ARTIFACT_DIR / "evaluation.json", "w", encoding="utf-8") as fp:
        json.dump(evaluation, fp, indent=2)

    print("Training complete.")
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
