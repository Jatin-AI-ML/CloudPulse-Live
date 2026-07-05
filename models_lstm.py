from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
try:
    from tensorflow import keras
except Exception:  # pragma: no cover - optional runtime dependency fallback
    keras = None

from cloudpulse.config import DEFAULT_LSTM_THRESHOLD_QUANTILE, RANDOM_STATE, USER_COL


@dataclass
class SequencePayload:
    sequences: np.ndarray
    end_row_indices: np.ndarray


def create_sequences(
    df: pd.DataFrame,
    scaled_feature_columns: list[str],
    window_size: int,
    user_col: str = USER_COL,
) -> SequencePayload:
    sequences: list[np.ndarray] = []
    end_rows: list[int] = []

    for _, group in df.groupby(user_col, sort=False):
        group = group.sort_values("Timestamp")
        values = group[scaled_feature_columns].to_numpy(dtype=np.float32)
        indices = group.index.to_numpy()
        if len(values) < window_size:
            continue
        for idx in range(window_size - 1, len(values)):
            window = values[idx - window_size + 1 : idx + 1]
            sequences.append(window)
            end_rows.append(int(indices[idx]))

    return SequencePayload(
        sequences=np.array(sequences, dtype=np.float32),
        end_row_indices=np.array(end_rows, dtype=int),
    )


def build_autoencoder(
    window_size: int,
    n_features: int,
    latent_dim: int = 32,
    dropout: float = 0.1,
) -> keras.Model:
    if keras is None:
        raise ImportError("TensorFlow is required for LSTM training but is not installed.")
    keras.utils.set_random_seed(RANDOM_STATE)

    inputs = keras.Input(shape=(window_size, n_features))
    x = keras.layers.LSTM(latent_dim, dropout=dropout, return_sequences=True)(inputs)
    x = keras.layers.LSTM(latent_dim // 2, dropout=dropout, return_sequences=False)(x)
    x = keras.layers.RepeatVector(window_size)(x)
    x = keras.layers.LSTM(latent_dim // 2, dropout=dropout, return_sequences=True)(x)
    x = keras.layers.LSTM(latent_dim, dropout=dropout, return_sequences=True)(x)
    outputs = keras.layers.TimeDistributed(keras.layers.Dense(n_features))(x)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return model


def train_autoencoder(
    model: keras.Model,
    train_sequences: np.ndarray,
    val_sequences: np.ndarray,
    epochs: int = 8,
    batch_size: int = 64,
) -> keras.callbacks.History:
    if keras is None:
        raise ImportError("TensorFlow is required for LSTM training but is not installed.")
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
        ),
    ]
    history = model.fit(
        train_sequences,
        train_sequences,
        validation_data=(val_sequences, val_sequences),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )
    return history


def reconstruction_scores(model: keras.Model, sequences: np.ndarray) -> np.ndarray:
    preds = model.predict(sequences, verbose=0)
    mse = np.mean(np.square(sequences - preds), axis=(1, 2))
    return mse


def threshold_from_scores(
    normal_scores: np.ndarray,
    quantile: float = DEFAULT_LSTM_THRESHOLD_QUANTILE,
) -> float:
    return float(np.quantile(normal_scores, quantile))


def binary_from_scores(scores: np.ndarray, threshold: float) -> np.ndarray:
    return (scores >= threshold).astype(int)


def save_lstm_artifacts(
    model: keras.Model,
    model_path: Path | str,
    metadata: dict,
    metadata_path: Path | str,
) -> None:
    if keras is None:
        raise ImportError("TensorFlow is required to save LSTM artifacts.")
    model.save(model_path)
    with open(metadata_path, "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)


def load_lstm_artifacts(
    model_path: Path | str,
    metadata_path: Path | str,
) -> tuple[keras.Model, dict]:
    if keras is None:
        raise ImportError("TensorFlow is required to load LSTM artifacts.")
    try:
        model = keras.models.load_model(model_path)
    except TypeError:
        # Keras 3+ may require safe_mode=False for custom layers.
        model = keras.models.load_model(model_path, safe_mode=False)
    with open(metadata_path, "r", encoding="utf-8") as fp:
        metadata = json.load(fp)
    return model, metadata
