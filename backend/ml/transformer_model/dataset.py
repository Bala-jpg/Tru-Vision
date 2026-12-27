"""Leak-free dataset preparation and live-webcam augmentation pipeline
for the TruVision 1D-CNN + Transformer sign language model.
"""

from __future__ import annotations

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


def generate_idle_samples(
    sample_count: int = 80,
    sequence_length: int = 30,
    feature_dim: int = 126,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize idle/background sequences (no hands, static jitter, slow drift)."""
    rng = rng or np.random.default_rng()
    idle_samples: List[np.ndarray] = []

    # 1. Complete zero sequences (camera on, no hands in frame)
    for _ in range(sample_count // 3):
        idle_samples.append(np.zeros((sequence_length, feature_dim), dtype=np.float32))

    # 2. Static resting hand with MediaPipe sensor jitter (sigma=0.015)
    for _ in range(sample_count // 3):
        base_frame = rng.uniform(-0.4, 0.4, size=(feature_dim,)).astype(np.float32)
        base_frame[0:3] = 0.0  # left wrist
        base_frame[63:66] = 0.0  # right wrist
        jitter = rng.normal(0, 0.015, size=(sequence_length, feature_dim)).astype(np.float32)
        seq = np.repeat(base_frame[np.newaxis, :], sequence_length, axis=0) + jitter
        idle_samples.append(seq)

    # 3. Slow drift (natural body sway / resting transition)
    for _ in range(sample_count - len(idle_samples)):
        base_frame = rng.uniform(-0.3, 0.3, size=(feature_dim,)).astype(np.float32)
        base_frame[0:3] = 0.0
        base_frame[63:66] = 0.0
        drift = np.linspace(0, 0.05, sequence_length)[:, np.newaxis]
        jitter = rng.normal(0, 0.01, size=(sequence_length, feature_dim)).astype(np.float32)
        seq = np.repeat(base_frame[np.newaxis, :], sequence_length, axis=0) + drift + jitter
        idle_samples.append(seq.astype(np.float32))

    return np.array(idle_samples, dtype=np.float32)


def _time_warp(seq: np.ndarray, speed: float) -> np.ndarray:
    """Resample a (T, F) sequence to simulate slower (speed < 1) or faster (speed > 1) signing."""
    t_len = seq.shape[0]
    src_len = max(2, int(round(t_len / speed)))
    src_idx = np.linspace(0, t_len - 1, src_len)
    dst_idx = np.linspace(0, t_len - 1, t_len)
    if speed < 1.0:
        # Slower signing: zoom into a contiguous sub-window and stretch to T
        window = max(10, int(round(t_len * speed)))
        start = int(np.random.randint(0, max(1, t_len - window + 1)))
        sub = seq[start : start + window]
        sub_idx = np.linspace(0, window - 1, window)
        new_idx = np.linspace(0, window - 1, t_len)
        return np.column_stack([np.interp(new_idx, sub_idx, sub[:, c]) for c in range(seq.shape[1])]).astype(
            np.float32
        )
    # Faster signing: compress sequence and zero-pad tail
    compressed = np.column_stack(
        [np.interp(np.linspace(0, t_len - 1, src_len), dst_idx, seq[:, c]) for c in range(seq.shape[1])]
    ).astype(np.float32)
    out = np.zeros_like(seq, dtype=np.float32)
    take = min(t_len, compressed.shape[0])
    out[:take] = compressed[:take]
    return out


def _rotate_hand_xy(hand: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate a (T, 21, 3) hand around its wrist in the XY image plane."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    out = hand.copy()
    x = hand[..., 0]
    y = hand[..., 1]
    out[..., 0] = c * x - s * y
    out[..., 1] = s * x + c * y
    return out


def augment_sequence(seq: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Apply live-webcam augmentations: speed warp, 2D rotation, scale, jitter, shift, dropout."""
    rng = rng or np.random.default_rng()
    aug = seq.copy().astype(np.float32)

    # 1. Temporal speed warp (slow/fast signing)
    if rng.random() < 0.7:
        speed = float(rng.uniform(0.75, 1.25))
        aug = _time_warp(aug, speed)

    # 2. Random 2D rotation around wrist (+- 15 deg) for active hands
    if rng.random() < 0.7:
        angle = float(rng.uniform(-np.deg2rad(15.0), np.deg2rad(15.0)))
        for start in (0, 63):
            block = aug[:, start : start + 63]
            if np.any(block != 0.0):
                hand = block.reshape(aug.shape[0], 21, 3)
                aug[:, start : start + 63] = _rotate_hand_xy(hand, angle).reshape(aug.shape[0], 63)

    # 3. Random scale (+- 12%)
    scale = float(rng.uniform(0.88, 1.12))
    aug = aug * scale

    # 4. Gaussian sensor jitter (only on non-zero frames to preserve dropouts)
    nonzero_mask = np.any(aug != 0.0, axis=1, keepdims=True)
    noise = rng.normal(0.0, 0.015, size=aug.shape).astype(np.float32)
    aug = np.where(nonzero_mask, aug + noise, 0.0)

    # 5. Small temporal shift (+- 3 frames)
    shift = int(rng.integers(-3, 4))
    if shift != 0:
        aug = np.roll(aug, shift, axis=0)

    # 6. Occasional frame dropout (simulate brief MediaPipe tracking blinks)
    if rng.random() < 0.35:
        drop_count = int(rng.integers(1, 3))
        drop_idx = rng.choice(aug.shape[0], size=drop_count, replace=False)
        aug[drop_idx] = 0.0

    # Keep wrist coordinates anchored at (0, 0, 0)
    aug[:, 0:3] = 0.0
    aug[:, 63:66] = 0.0
    return aug.astype(np.float32)


def select_classes(
    all_y: np.ndarray,
    all_labels: List[str],
    target_words: List[str] | None = None,
    use_all_classes: bool = False,
    min_samples: int = 15,
) -> Tuple[List[str], List[Tuple[int, int]]]:
    """Select target classes and map source dataset indices to contiguous [1..N] indices."""
    selected_labels = ["idle"]
    source_class_indices: List[Tuple[int, int]] = []

    if target_words:
        for word in target_words:
            w = word.lower()
            matches = [idx for idx, lbl in enumerate(all_labels) if lbl == w]
            if matches:
                selected_labels.append(w)
                source_class_indices.append((matches[0], len(selected_labels) - 1))
            else:
                print(f"[Dataset] Warning: Word '{word}' not found in source dataset.")
    elif use_all_classes:
        counts = np.bincount(all_y, minlength=len(all_labels))
        for orig_idx, lbl in enumerate(all_labels):
            if counts[orig_idx] >= min_samples:
                selected_labels.append(lbl)
                source_class_indices.append((orig_idx, len(selected_labels) - 1))
    else:
        for word in CORE_SIGN_WORDS:
            matches = [idx for idx, lbl in enumerate(all_labels) if lbl == word]
            if matches:
                selected_labels.append(word)
                source_class_indices.append((matches[0], len(selected_labels) - 1))

    return selected_labels, source_class_indices


def prepare_dataset(
    npz_path: Path,
    target_words: List[str] | None = None,
    use_all_classes: bool = False,
    min_samples: int = 15,
    val_split: float = 0.2,
    augment_factor: int = 6,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, str], Dict[int, float]]:
    """Load processed.npz, split RAW clips first (zero leakage), then augment train ONLY."""
    rng = np.random.default_rng(seed)

    with np.load(npz_path, allow_pickle=False) as data:
        all_x = data["x"].astype(np.float32)
        all_y = data["y"].astype(np.int64)
        all_labels = [str(lbl).lower() for lbl in data["labels"]]

    selected_labels, source_class_indices = select_classes(
        all_y,
        all_labels,
        target_words=target_words,
        use_all_classes=use_all_classes,
        min_samples=min_samples,
    )
    new_label_map = {str(i): lbl for i, lbl in enumerate(selected_labels)}
    print(f"[Dataset] Selected {len(selected_labels)} classes (including 'idle').")

    raw_x: List[np.ndarray] = []
    raw_y: List[int] = []
    for orig_idx, new_idx in source_class_indices:
        class_samples = all_x[all_y == orig_idx]
        for s in class_samples:
            raw_x.append(s)
            raw_y.append(new_idx)

    raw_x_arr = np.array(raw_x, dtype=np.float32)
    raw_y_arr = np.array(raw_y, dtype=np.int64)

    # 1. Split RAW clips FIRST so augmented copies can NEVER leak into validation
    x_train_raw, x_val_raw, y_train_raw, y_val_raw = train_test_split(
        raw_x_arr, raw_y_arr, test_size=val_split, random_state=seed, stratify=raw_y_arr
    )
    print(f"[Dataset] Raw split -> train: {len(x_train_raw)}, val: {len(x_val_raw)} (zero leakage).")

    # 2. Augment TRAINING split only
    train_x: List[np.ndarray] = []
    train_y: List[int] = []
    for s, lbl in zip(x_train_raw, y_train_raw):
        train_x.append(s)
        train_y.append(int(lbl))
        for _ in range(augment_factor):
            train_x.append(augment_sequence(s, rng=rng))
            train_y.append(int(lbl))

    # 3. Add synthetic 'idle' samples separately to train and val (disjoint)
    avg_train_per_class = max(20, len(train_x) // max(1, len(selected_labels) - 1))
    avg_val_per_class = max(10, len(x_val_raw) // max(1, len(selected_labels) - 1))

    idle_train = generate_idle_samples(sample_count=avg_train_per_class, rng=rng)
    idle_val = generate_idle_samples(sample_count=avg_val_per_class, rng=rng)

    for s in idle_train:
        train_x.append(s)
        train_y.append(0)

    val_x = np.concatenate([x_val_raw, idle_val], axis=0)
    val_y = np.concatenate([y_val_raw, np.zeros(len(idle_val), dtype=np.int64)], axis=0)

    x_train = np.array(train_x, dtype=np.float32)
    y_train = np.array(train_y, dtype=np.int64)

    # Shuffle training set
    perm = rng.permutation(len(x_train))
    x_train = x_train[perm]
    y_train = y_train[perm]

    # Balanced inverse-frequency class weights
    counts = np.bincount(y_train, minlength=len(selected_labels)).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    total = float(len(y_train))
    n_classes = float(len(selected_labels))
    class_weights = {i: float(total / (n_classes * counts[i])) for i in range(len(selected_labels))}

    print(
        f"[Dataset] Final tensors -> x_train: {x_train.shape}, x_val: {val_x.shape}, "
        f"classes: {len(selected_labels)}."
    )
    return x_train, val_x, y_train, val_y, new_label_map, class_weights


def prepare_core_dataset(
    npz_path: Path,
    target_words: List[str] | None = None,
    val_split: float = 0.2,
    augment_factor: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, str]]:
    """Backwards-compatible wrapper returning (x_train, x_val, y_train, y_val, label_map)."""
    x_train, x_val, y_train, y_val, label_map, _ = prepare_dataset(
        npz_path=npz_path,
        target_words=target_words,
        use_all_classes=False,
        val_split=val_split,
        augment_factor=augment_factor,
    )
    return x_train, x_val, y_train, y_val, label_map
