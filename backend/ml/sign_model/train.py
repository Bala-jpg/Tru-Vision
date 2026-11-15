"""Train and evaluate TruVision's 30-frame ISL LSTM from a prepared NPZ file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def build_model(tf, sign_count: int):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(30, 126)),
            tf.keras.layers.GaussianNoise(0.015),
            tf.keras.layers.Bidirectional(
                tf.keras.layers.LSTM(128, return_sequences=True, recurrent_dropout=0.1)
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Bidirectional(
                tf.keras.layers.LSTM(64, recurrent_dropout=0.1)
            ),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(sign_count, activation="softmax"),
        ],
        name="truvision_sign_bilstm",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the TruVision two-layer sign LSTM.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "processed.npz",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "weights" / "sign_lstm_model.h5",
    )
    args = parser.parse_args()

    try:
        import tensorflow as tf
        from sklearn.model_selection import train_test_split
    except ImportError as error:
        raise SystemExit(
            "Training requires the optional ML dependencies. Install with: "
            "pip install -e .[ml]"
        ) from error

    if not 0.05 <= args.validation_split <= 0.5:
        raise SystemExit("--validation-split must be between 0.05 and 0.5")
    with np.load(args.data, allow_pickle=False) as dataset:
        x = dataset["x"].astype(np.float32)
        y = dataset["y"].astype(np.int64)
        labels = dataset["labels"].astype(str).tolist()
    if x.ndim != 3 or x.shape[1:] != (30, 126):
        raise SystemExit(f"Expected training data shape (samples, 30, 126); got {x.shape}")
    if len(x) != len(y) or len(labels) < 2 or len(np.unique(y)) < 2:
        raise SystemExit("Training data must contain at least two labelled sign classes.")
    if np.min(y) < 0 or np.max(y) >= len(labels):
        raise SystemExit("Label indices do not match the label list in the NPZ file.")

    class_counts = np.bincount(y, minlength=len(labels))
    stratify = y if np.all(class_counts[class_counts > 0] >= 2) else None
    x_train, x_val, y_train, y_val = train_test_split(
        x,
        y,
        test_size=args.validation_split,
        random_state=42,
        stratify=stratify,
    )
    model = build_model(tf, len(labels))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=15, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(args.output), monitor="val_accuracy", save_best_only=True
        ),
    ]
    model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    loss, accuracy = model.evaluate(x_val, y_val, verbose=0)
    print(f"Held-out accuracy: {accuracy:.3%}; loss: {loss:.4f}")
    label_map = {str(index): label for index, label in enumerate(labels)}
    label_map_path = Path(__file__).resolve().parent.parent / "data" / "label_map.json"
    label_map_path.write_text(json.dumps(label_map, indent=2), encoding="utf-8")
    print(f"Saved best model to {args.output} and labels to {label_map_path}")
    if accuracy < 0.80:
        raise SystemExit("Validation accuracy is below the 80% project target.")


if __name__ == "__main__":
    main()
