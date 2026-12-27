"""Automated Keras vs NumpyTransformerSignEngine parity testing utility.

Usage:
  1. On Google Colab (where TensorFlow/Keras works), export golden reference outputs:
     python model_parity_test.py --export-golden \
         --weights sign_transformer_model.keras \
         --labels transformer_label_map.json \
         --data processed.npz \
         --out-dir parity_golden \
         --count 100

  2. Locally on Windows (no TensorFlow required — zero security policy changes):
     python model_parity_test.py --compare \
         --weights backend/ml/sign_model/weights/sign_transformer_model.keras \
         --labels backend/ml/sign_model/weights/transformer_label_map.json \
         --in-dir parity_golden
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.sign_engine import NumpyTransformerSignEngine, TransformerSignEngine  # noqa: E402


def export_golden(weights: Path, labels_path: Path, data_path: Path, out_dir: Path, count: int) -> None:
    keras_engine = TransformerSignEngine(weights, labels_path)
    if not keras_engine.is_ready:
        raise RuntimeError("TensorFlow/Keras is not available in this environment.")

    with np.load(data_path, allow_pickle=False) as d:
        x = d["x"].astype(np.float32)
        y = d["y"].astype(np.int64)
        all_labels = [str(l).lower() for l in d["labels"]]

    active_words = [v for v in keras_engine.label_map.values() if v != "idle" and v in all_labels]
    selected: list[np.ndarray] = []
    selected_labels: list[str] = []
    for w in active_words:
        idxs = np.where(y == all_labels.index(w))[0]
        if len(idxs) > 0:
            selected.append(x[int(idxs[0])])
            selected_labels.append(w)
        if len(selected) >= count:
            break

    inputs = np.stack(selected).astype(np.float32)
    probs = np.stack([keras_engine.predict_proba(seq) for seq in inputs]).astype(np.float32)
    top1 = np.argmax(probs, axis=-1)
    top3 = np.argsort(probs, axis=-1)[:, -3:][:, ::-1]

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "parity_inputs.npy", inputs)
    np.save(out_dir / "parity_keras_probs.npy", probs)
    (out_dir / "parity_metadata.json").write_text(
        json.dumps(
            {
                "count": int(len(inputs)),
                "ground_truth": selected_labels,
                "keras_top1": [int(i) for i in top1],
                "keras_top3": [[int(j) for j in row] for row in top3],
                "label_map": keras_engine.label_map,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Parity] Exported {len(inputs)} golden Keras sequences to {out_dir}")


def compare_local(weights: Path, labels_path: Path, in_dir: Path, atol: float = 1e-4) -> None:
    inputs = np.load(in_dir / "parity_inputs.npy").astype(np.float32)
    keras_probs = np.load(in_dir / "parity_keras_probs.npy").astype(np.float32)
    numpy_engine = NumpyTransformerSignEngine(weights, labels_path)
    if not numpy_engine.is_ready:
        raise RuntimeError("NumpyTransformerSignEngine failed to load weights.")

    numpy_probs = np.stack([numpy_engine.predict_proba(seq) for seq in inputs]).astype(np.float32)
    abs_diff = np.abs(keras_probs - numpy_probs)
    max_diff = float(abs_diff.max())
    mean_diff = float(abs_diff.mean())

    k_top1 = np.argmax(keras_probs, axis=-1)
    n_top1 = np.argmax(numpy_probs, axis=-1)
    top1_agree = float(np.mean(k_top1 == n_top1))

    k_top3 = np.argsort(keras_probs, axis=-1)[:, -3:]
    n_top3 = np.argsort(numpy_probs, axis=-1)[:, -3:]
    top3_agree = float(np.mean([set(a) == set(b) for a, b in zip(k_top3, n_top3)]))

    print(f"[Parity] Sequences compared : {len(inputs)}")
    print(f"[Parity] Max abs diff       : {max_diff:.8f}")
    print(f"[Parity] Mean abs diff      : {mean_diff:.8f}")
    print(f"[Parity] Top-1 agreement    : {top1_agree*100:.2f}%")
    print(f"[Parity] Top-3 agreement    : {top3_agree*100:.2f}%")

    if max_diff > atol or top1_agree < 1.0:
        raise SystemExit(
            f"PARITY CHECK FAILED: max_diff={max_diff:.6f} (tol={atol}), top1_agree={top1_agree:.4f}"
        )
    print("[Parity] PASSED — NumpyTransformerSignEngine matches Keras output.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Keras vs NumpyTransformerSignEngine parity tool.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--export-golden", action="store_true")
    group.add_argument("--compare", action="store_true")
    parser.add_argument(
        "--weights",
        type=Path,
        default=BACKEND_DIR / "ml" / "sign_model" / "weights" / "sign_transformer_model.keras",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=BACKEND_DIR / "ml" / "sign_model" / "weights" / "transformer_label_map.json",
    )
    parser.add_argument("--data", type=Path, default=BACKEND_DIR / "ml" / "data" / "processed.npz")
    parser.add_argument("--out-dir", type=Path, default=Path("parity_golden"))
    parser.add_argument("--in-dir", type=Path, default=Path("parity_golden"))
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args()

    if args.export_golden:
        export_golden(args.weights, args.labels, args.data, args.out_dir, args.count)
    else:
        compare_local(args.weights, args.labels, args.in_dir, atol=args.atol)


if __name__ == "__main__":
    main()
