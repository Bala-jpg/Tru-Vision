"""Train the TruVision 1D-CNN + Transformer Sign Recognition Model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf

from dataset import prepare_core_dataset
from model import build_sign_transformer_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the 1D-CNN + Transformer sign classifier.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "processed.npz",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--output-weights",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "sign_model" / "weights" / "sign_transformer_model.keras",
    )
    parser.add_argument(
        "--output-labels",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "sign_model" / "weights" / "transformer_label_map.json",
    )
    args = parser.parse_args()

    print("[Train] Loading and preparing core dataset with idle class...")
    x_train, x_val, y_train, y_val, label_map = prepare_core_dataset(args.data)

    num_classes = len(label_map)
    print(f"[Train] Training set: {x_train.shape}, Validation set: {x_val.shape}")

    # Save label map
    args.output_labels.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_labels, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)
    print(f"[Train] Saved label map to: {args.output_labels}")

    print("[Train] Building 1D-CNN + Transformer architecture...")
    model = build_sign_transformer_model(
        sequence_length=30,
        feature_dim=126,
        num_classes=num_classes,
        embedding_dim=128,
        num_heads=4,
        ffn_dim=256,
        dropout=0.2,
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=12, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(args.output_weights),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    print("[Train] Starting training...")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    print("[Train] Evaluating final model on validation split...")
    val_loss, val_acc = model.evaluate(x_val, y_val, verbose=0)
    print(f"[Train] Final Validation Accuracy: {val_acc * 100:.2f}% (Loss: {val_loss:.4f})")
    print(f"[Train] Model weights saved to: {args.output_weights}")


if __name__ == "__main__":
    main()
