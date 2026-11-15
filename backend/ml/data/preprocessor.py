"""Turn per-frame MediaPipe hand landmarks into fixed-length LSTM examples.

Input tables use either long columns (`frame`, `type`, `landmark_index`, `x`, `y`,
`z`) or wide names such as `x_left_hand_0` / `x_right_hand_20`. A `manifest.csv`
with `path,label` columns can provide labels; otherwise the parent folder name
is used as the label. Video files are kept as separate examples for validation.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
from pathlib import Path

import numpy as np

FRAME_COUNT = 30
FEATURE_COUNT = 126
AXES = ("x", "y", "z")
SUPPORTED_EXTENSIONS = {".parquet", ".csv"}
WIDE_COLUMN_PATTERNS = (
    re.compile(r"^(?P<axis>[xyz])_(?P<hand>left_hand|right_hand)_(?P<index>\d+)$"),
    re.compile(r"^(?P<hand>left_hand|right_hand)_(?P<axis>[xyz])_(?P<index>\d+)$"),
)


def normalize_hand(points: np.ndarray) -> np.ndarray:
    """Normalize one 21x3 hand around its wrist and by its maximum wrist radius."""
    if points.shape != (21, 3) or not np.isfinite(points).all():
        return np.zeros((21, 3), dtype=np.float32)
    relative = points.astype(np.float32) - points[0]
    scale = max(float(np.linalg.norm(relative, axis=1).max()), 1e-6)
    return relative / scale


def normalize_frame(points: np.ndarray) -> np.ndarray:
    """Normalize a frame ordered as left-hand then right-hand xyz landmarks."""
    if points.shape != (42, 3):
        return np.zeros(FEATURE_COUNT, dtype=np.float32)
    return np.concatenate((normalize_hand(points[:21]), normalize_hand(points[21:]))).reshape(-1)


def pad_or_sample(sequence: np.ndarray, frame_count: int = FRAME_COUNT) -> np.ndarray:
    """Uniformly sample long clips and zero-pad short clips to the model window."""
    if sequence.ndim != 2 or sequence.shape[1] != FEATURE_COUNT or len(sequence) == 0:
        raise ValueError(f"Expected a nonempty (frames, {FEATURE_COUNT}) sequence")
    if len(sequence) >= frame_count:
        indices = np.linspace(0, len(sequence) - 1, frame_count).round().astype(int)
        return sequence[indices].astype(np.float32)
    result = np.zeros((frame_count, FEATURE_COUNT), dtype=np.float32)
    result[: len(sequence)] = sequence
    return result


def _frame_points_fast(table, frame_col: str, type_col: str, index_col: str) -> np.ndarray:
    """Fast vectorized extraction for long-format tables (avoids iterrows)."""
    # Filter only hand rows
    type_series = table[type_col].astype(str).str.lower()
    is_hand = type_series.isin(["left_hand", "right_hand"])
    hands_df = table[is_hand]

    if hands_df.empty:
        return np.zeros((1, FEATURE_COUNT), dtype=np.float32)

    # Calculate global landmark slot: 0..20 for left hand, 21..41 for right hand
    offset = np.where(hands_df[type_col].astype(str).str.lower() == "right_hand", 21, 0)
    idx = offset + hands_df[index_col].astype(int)

    # Valid landmark indices only (0..41)
    valid_idx = (idx >= 0) & (idx < 42)
    if not valid_idx.all():
        hands_df = hands_df[valid_idx]
        idx = idx[valid_idx]

    frames = sorted(hands_df[frame_col].unique())
    frame_to_row = {f: i for i, f in enumerate(frames)}
    row_indices = hands_df[frame_col].map(frame_to_row).to_numpy()
    col_indices = idx.to_numpy()

    # Build raw 3D array: (frames, 42 landmarks, 3 coords)
    arr = np.zeros((len(frames), 42, 3), dtype=np.float32)
    for axis_idx, axis in enumerate(AXES):
        vals = hands_df[axis].to_numpy(dtype=np.float32)
        arr[row_indices, col_indices, axis_idx] = vals

    # Vectorized normalization per frame
    normalized_frames = [normalize_frame(arr[i]) for i in range(len(frames))]
    return np.asarray(normalized_frames, dtype=np.float32)


def table_to_sequence(table) -> np.ndarray:
    """Extract hand-only 126-feature frames from a Pandas DataFrame."""
    columns = {str(column).lower(): column for column in table.columns}
    long_columns = {"frame", "type", "landmark_index", "x", "y", "z"}
    if long_columns.issubset(columns):
        return _frame_points_fast(
            table,
            columns["frame"],
            columns["type"],
            columns["landmark_index"],
        )

    parsed_columns: dict[tuple[str, str, int], object] = {}
    for lowered, original in columns.items():
        for pattern in WIDE_COLUMN_PATTERNS:
            match = pattern.fullmatch(lowered)
            if match:
                parsed_columns[
                    (match.group("hand"), match.group("axis"), int(match.group("index")))
                ] = original
                break

    if not parsed_columns:
        raise ValueError(
            "No MediaPipe hand columns found; expected long-format frame/type/landmark_index/x/y/z "
            "or wide x_left_hand_0-style columns."
        )

    # Wide format parsing
    frame_count = len(table)
    points_arr = np.zeros((frame_count, 42, 3), dtype=np.float32)
    for hand_offset, hand in ((0, "left_hand"), (21, "right_hand")):
        for landmark_index in range(21):
            for axis_index, axis in enumerate(AXES):
                column = parsed_columns.get((hand, axis, landmark_index))
                if column is not None and column in table.columns:
                    points_arr[:, hand_offset + landmark_index, axis_index] = table[column].fillna(0).to_numpy(dtype=np.float32)

    normalized_frames = [normalize_frame(points_arr[i]) for i in range(frame_count)]
    return np.asarray(normalized_frames, dtype=np.float32)


def _read_table(path: Path):
    import pandas as pd

    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _manifest_examples(root: Path):
    import pandas as pd

    manifest_path = root / "manifest.csv"
    if not manifest_path.exists():
        return None
    manifest = pd.read_csv(manifest_path)
    if not {"path", "label"}.issubset(manifest.columns):
        raise ValueError("manifest.csv must contain `path` and `label` columns")
    examples = []
    for row in manifest.itertuples(index=False):
        source = (root / str(row.path)).resolve()
        if root.resolve() not in source.parents:
            raise ValueError(f"Manifest path escapes the dataset folder: {row.path}")
        examples.append((source, str(row.label)))
    return examples


def iter_examples(root: Path):
    """Yield one labelled clip per table, preferring manifest labels when supplied."""
    manifest = _manifest_examples(root)
    if manifest is not None:
        for path, label in manifest:
            yield path, label
        return

    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in SUPPORTED_EXTENSIONS and path.name.lower() != "manifest.csv":
            label = path.parent.name
            if label.lower() in {"raw", "dataset", "data"}:
                label = path.stem.split("_")[0]
            yield path, label


def _process_single_file(item: tuple[Path, str]) -> tuple[np.ndarray, str] | None:
    path, label = item
    try:
        table = _read_table(path)
        sequence = table_to_sequence(table)
        padded = pad_or_sample(sequence)
        return (padded, label)
    except Exception as error:
        # Silently skip corrupted/empty takes
        return None


def preprocess_dataset(root: Path, labels: set[str] | None = None, max_workers: int | None = None):
    label_set = {label.casefold() for label in labels} if labels else None
    
    # Collect all items first
    items = []
    for path, label in iter_examples(root):
        if label_set is not None and label.casefold() not in label_set:
            continue
        items.append((path, label))

    total = len(items)
    if total == 0:
        raise ValueError(
            f"No matching labelled clips found in {root}. Check folder structure and manifest.csv."
        )

    workers = max_workers or min(os.cpu_count() or 4, 16)
    print(f"Preprocessing {total} landmark files across {workers} parallel CPU workers...")

    examples = []
    completed = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        for result in executor.map(_process_single_file, items, chunksize=16):
            completed += 1
            if result is not None:
                examples.append(result)
            if completed % 100 == 0 or completed == total:
                print(f"Progress: [{completed}/{total}] files ({completed * 100 // total}%) - {len(examples)} valid sequences extracted.", flush=True)

    if not examples:
        raise ValueError("No valid hand-landmark sequences could be processed.")

    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare INCLUDE clips for the TruVision LSTM.")
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parent / "dataset" / "raw")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "processed.npz")
    parser.add_argument("--labels", help="Optional comma-separated labels to retain.")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel workers.")
    args = parser.parse_args()

    labels = {label.strip() for label in args.labels.split(",")} if args.labels else None
    examples = preprocess_dataset(args.input, labels, args.workers)

    print("Stacking arrays and building label map...")
    x = np.stack([sequence for sequence, _ in examples]).astype(np.float32)
    names = sorted({label for _, label in examples})
    label_to_index = {label: index for index, label in enumerate(names)}
    y = np.asarray([label_to_index[label] for _, label in examples], dtype=np.int64)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, x=x, y=y, labels=np.asarray(names))
    label_map_path = args.output.with_name("label_map.json")
    label_map_path.write_text(
        json.dumps({str(index): label for label, index in label_to_index.items()}, indent=2)
    )
    print(f"SUCCESS: Saved {len(examples)} clips across {len(names)} signs to {args.output}")
    print(f"Saved label map to {label_map_path}")


if __name__ == "__main__":
    main()
