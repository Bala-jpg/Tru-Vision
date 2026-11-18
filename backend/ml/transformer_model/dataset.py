"""Dataset preparation and augmentation pipeline for the 1D-CNN Transformer model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

CORE_SIGN_WORDS = [
    "hello",
    "thankyou",
    "good",
    "goodmorning",
    "goodafternoon",
    "goodevening",
    "goodnight",
    "happy",
    "friend",
    "family",
    "father",
    "mother",
    "brother",
    "sister",
    "alright",
    "house",
    "school",
    "hospital",
    "doctor",
    "teacher",
    "time",
    "today",
    "tomorrow",
    "yesterday",
]


def generate_idle_samples(sample_count: int = 50, sequence_length: int = 30, feature_dim: int = 126) -> np.ndarray:
    """Synthesize idle/background sequences (resting hands, micro-jitter, zero frames)."""
    idle_samples = []

    # 1. Complete zero sequences (camera on, no hands in frame)
    for _ in range(sample_count // 3):
        idle_samples.append(np.zeros((sequence_length, feature_dim), dtype=np.float32))

    # 2. Static resting hand with MediaPipe sensor jitter (sigma=0.015)
    for _ in range(sample_count // 3):
        base_frame = np.random.uniform(-0.4, 0.4, size=(feature_dim,)).astype(np.float32)
        base_frame[0:3] = 0.0  # wrist
        base_frame[63:66] = 0.0
        jitter = np.random.normal(0, 0.015, size=(sequence_length, feature_dim)).astype(np.float32)
        seq = np.repeat(base_frame[np.newaxis, :], sequence_length, axis=0) + jitter
        idle_samples.append(seq)

    # 3. Slow drift (sub-gesture movements like natural body sway)
    for _ in range(sample_count - len(idle_samples)):
        base_frame = np.random.uniform(-0.3, 0.3, size=(feature_dim,)).astype(np.float32)
        base_frame[0:3] = 0.0
        drift = np.linspace(0, 0.05, sequence_length)[:, np.newaxis]
        jitter = np.random.normal(0, 0.01, size=(sequence_length, feature_dim)).astype(np.float32)
        seq = np.repeat(base_frame[np.newaxis, :], sequence_length, axis=0) + drift + jitter
        idle_samples.append(seq.astype(np.float32))

    return np.array(idle_samples, dtype=np.float32)


def augment_sequence(seq: np.ndarray) -> np.ndarray:
    """Applies random scale, temporal roll, and Gaussian noise."""
    aug = seq.copy()
    # Random scaling (+- 5%)
    scale = np.random.uniform(0.95, 1.05)
    aug = aug * scale
    # Gaussian noise
    noise = np.random.normal(0, 0.01, size=aug.shape).astype(np.float32)
    aug = aug + noise
    # Random temporal shift (+- 2 frames)
    shift = np.random.randint(-2, 3)
    if shift != 0:
        aug = np.roll(aug, shift, axis=0)
    return aug.astype(np.float32)


def prepare_core_dataset(
    npz_path: Path,
    target_words: List[str] | None = None,
    val_split: float = 0.2,
    augment_factor: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, str]]:
    """Loads processed.npz, filters core classes, injects idle class, and generates splits."""
    target_words = target_words or CORE_SIGN_WORDS

    with np.load(npz_path, allow_pickle=False) as data:
        all_x = data["x"].astype(np.float32)
        all_y = data["y"].astype(np.int64)
        all_labels = [str(lbl).lower() for lbl in data["labels"]]

    # Build filtered label map: "idle" is index 0
    selected_labels = ["idle"]
    source_class_indices = []

    for word in target_words:
        matches = [idx for idx, lbl in enumerate(all_labels) if lbl == word]
        if matches:
            selected_labels.append(word)
            source_class_indices.append((matches[0], len(selected_labels) - 1))
        else:
            print(f"[Dataset] Warning: Word '{word}' not found in source dataset.")

    new_label_map = {str(i): lbl for i, lbl in enumerate(selected_labels)}
    print(f"[Dataset] Configured {len(selected_labels)} classes (including 'idle').")

    filtered_x = []
    filtered_y = []

    for orig_idx, new_idx in source_class_indices:
        mask = all_y == orig_idx
        class_samples = all_x[mask]

        # Original samples
        for s in class_samples:
            filtered_x.append(s)
            filtered_y.append(new_idx)

        # Augmented samples to balance dataset
        for _ in range(augment_factor):
            for s in class_samples:
                filtered_x.append(augment_sequence(s))
                filtered_y.append(new_idx)

    # Ingest idle samples
    idle_samples = generate_idle_samples(sample_count=len(class_samples) * (1 + augment_factor))
    for s in idle_samples:
        filtered_x.append(s)
        filtered_y.append(0)  # class 0 is idle

    x = np.array(filtered_x, dtype=np.float32)
    y = np.array(filtered_y, dtype=np.int64)

    print(f"[Dataset] Total samples prepared: {len(x)} across {len(selected_labels)} classes.")

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=val_split, random_state=42, stratify=y
    )
    return x_train, x_val, y_train, y_val, new_label_map
