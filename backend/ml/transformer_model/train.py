"""Train the TruVision 1D-CNN + Transformer Sign Recognition Model.

Supports the full 135-class (--all-classes --min-samples 15) or 262-class
(--all-classes --min-samples 1) INCLUDE vocabulary with leak-free validation,
live-webcam augmentations, label smoothing, class weighting, and cosine LR.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from dataset import prepare_dataset
from model import build_sign_transformer_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the 1D-CNN + Transformer sign classifier.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "processed.npz",
    )
    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="Train on all classes from processed.npz meeting --min-samples (instead of 24 core signs).",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=15,
        help="Minimum raw clips per class when --all-classes is set (15 -> 135 classes, 1 -> 262 classes).",
    )
    parser.add_argument("--augment-factor", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--ffn-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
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

    print("[Train] Preparing leak-free dataset with webcam augmentations...")
    x_train, x_val, y_train, y_val, label_map, class_weights = prepare_dataset(
        args.data,
        use_all_classes=args.all_classes,
        min_samples=args.min_samples,
        augment_factor=args.augment_factor,
    )

    num_classes = len(label_map)
    y_train_oh = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
    y_val_oh = tf.keras.utils.to_categorical(y_val, num_classes=num_classes)

    args.output_labels.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_labels, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)
    print(f"[Train] Saved {num_classes}-class label map to: {args.output_labels}")

    print("[Train] Building 1D-CNN + Transformer architecture...")
    model = build_sign_transformer_model(
        sequence_length=30,
        feature_dim=126,
        num_classes=num_classes,
        embedding_dim=args.embedding_dim,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        dropout=args.dropout,
    )

    steps_per_epoch = max(1, int(np.ceil(len(x_train) / args.batch_size)))
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-3,
        decay_steps=steps_per_epoch * args.epochs,
        alpha=0.05,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr_schedule),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
        metrics=[
            tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_accuracy"),
        ],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=15, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(args.output_weights),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    print("[Train] Starting training...")
    model.fit(
        x_train,
        y_train_oh,
        validation_data=(x_val, y_val_oh),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    print("[Train] Evaluating final model on untouched raw validation split...")
    val_loss, val_acc, val_top3 = model.evaluate(x_val, y_val_oh, verbose=0)
    print(
        f"[Train] Honest Validation -> Top-1: {val_acc * 100:.2f}%, "
        f"Top-3: {val_top3 * 100:.2f}% (Loss: {val_loss:.4f})"
    )
    print(f"[Train] Weights saved to: {args.output_weights}")


if __name__ == "__main__":
    main()
