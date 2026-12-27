"""Sign recognition engine abstractions and model implementations."""

from __future__ import annotations

import abc
import io
import json
import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np

try:
    import h5py
except ImportError:
    h5py = None

# Optional TensorFlow import (capture exact error so DLL/policy blocks aren't hidden)
_TF_IMPORT_ERROR: str | None = None
try:
    import tensorflow as tf
except Exception as _tf_exc:
    tf = None
    _TF_IMPORT_ERROR = f"{type(_tf_exc).__name__}: {_tf_exc}"


class BaseSignEngine(abc.ABC):
    """Abstract interface for sign classification neural network engines."""

    @abc.abstractmethod
    def predict(self, sequence: np.ndarray) -> Tuple[str, float]:
        """Classify a 30-frame landmark sequence (shape: [30, 126]).

        Returns (label, confidence).
        """
        raise NotImplementedError


class LSTMSignEngine(BaseSignEngine):
    """Bi-LSTM sequence classification engine."""

    def __init__(self, weights_path: Path, label_map_path: Path):
        self.weights_path = Path(weights_path)
        self.label_map_path = Path(label_map_path)
        self.model = None
        self.label_map: dict[str, str] = {}
        self._load_label_map()
        self._load_weights()

    def _load_label_map(self) -> None:
        if self.label_map_path.exists():
            try:
                with open(self.label_map_path, "r", encoding="utf-8") as f:
                    self.label_map = json.load(f)
            except Exception as e:
                print(f"[LSTMSignEngine] Failed to load label map: {e}")

    def _load_weights(self) -> None:
        if tf is None:
            reason = _TF_IMPORT_ERROR or "TensorFlow is not installed."
            print(f"[LSTMSignEngine] TensorFlow unavailable: {reason}")
            return

        if self.weights_path.exists():
            try:
                self.model = tf.keras.models.load_model(str(self.weights_path))
                print(f"[LSTMSignEngine] Loaded model weights from {self.weights_path}")
            except Exception as e:
                print(f"[LSTMSignEngine] Failed to load model weights: {e}")
        else:
            print(f"[LSTMSignEngine] No weights file found at {self.weights_path}")

    @property
    def is_ready(self) -> bool:
        return self.model is not None and bool(self.label_map)

    def predict(self, sequence: np.ndarray) -> Tuple[str, float]:
        if not self.is_ready:
            return "unknown", 0.0

        try:
            # Input shape: (1, 30, 126)
            tensor = np.expand_dims(sequence.astype(np.float32), axis=0)
            predictions = self.model.predict(tensor, verbose=0)[0]
            max_idx = int(np.argmax(predictions))
            confidence = float(predictions[max_idx])
            label = self.label_map.get(str(max_idx), "unknown")
            return label, confidence
        except Exception as e:
            print(f"[LSTMSignEngine] Inference error: {e}")
            return "error", 0.0


class TransformerSignEngine(BaseSignEngine):
    """Google GISLR-style 1D-CNN + Transformer sequence engine (Phase 2)."""

    def __init__(self, weights_path: Path, label_map_path: Path):
        self.weights_path = Path(weights_path)
        self.label_map_path = Path(label_map_path)
        self.model = None
        self.label_map: dict[str, str] = {}
        self._load_label_map()
        self._load_weights()

    def _load_label_map(self) -> None:
        if self.label_map_path.exists():
            try:
                with open(self.label_map_path, "r", encoding="utf-8") as f:
                    self.label_map = json.load(f)
            except Exception as e:
                print(f"[TransformerSignEngine] Failed to load label map: {e}")

    def _load_weights(self) -> None:
        if tf is None:
            reason = _TF_IMPORT_ERROR or "TensorFlow is not installed."
            print(f"[TransformerSignEngine] TensorFlow unavailable: {reason}")
            return

        if self.weights_path.exists():
            try:
                from ml.transformer_model.model import PositionalEmbedding, TransformerBlock

                self.model = tf.keras.models.load_model(
                    str(self.weights_path),
                    custom_objects={
                        "PositionalEmbedding": PositionalEmbedding,
                        "TransformerBlock": TransformerBlock,
                    },
                )
                print(f"[TransformerSignEngine] Loaded 1D-CNN Transformer model weights from {self.weights_path}")
            except Exception as e:
                print(f"[TransformerSignEngine] Failed to load transformer weights: {e}")
        else:
            print(f"[TransformerSignEngine] No weights found at {self.weights_path}")

    @property
    def is_ready(self) -> bool:
        return self.model is not None and bool(self.label_map)

    def predict_proba(self, sequence: np.ndarray) -> np.ndarray:
        """Return full probability vector over all classes (shape: [num_classes])."""
        if not self.is_ready:
            return np.zeros((max(1, len(self.label_map)),), dtype=np.float32)
        tensor = np.expand_dims(sequence.astype(np.float32), axis=0)
        return np.asarray(self.model.predict(tensor, verbose=0)[0], dtype=np.float32)

    def predict(self, sequence: np.ndarray) -> Tuple[str, float]:
        if not self.is_ready:
            return "unknown", 0.0

        try:
            predictions = self.predict_proba(sequence)
            max_idx = int(np.argmax(predictions))
            confidence = float(predictions[max_idx])
            label = self.label_map.get(str(max_idx), "unknown")
            return label, confidence
        except Exception as e:
            print(f"[TransformerSignEngine] Inference error: {e}")
            return "error", 0.0


class NumpyTransformerSignEngine(BaseSignEngine):
    """Zero-TensorFlow pure-NumPy inference engine for the 1D-CNN + Transformer .keras archive.

    Reads trained weights directly from `model.weights.h5` inside the `.keras` zip file
    using `h5py` + `numpy`, avoiding unsigned TensorFlow native DLLs blocked by Windows
    Application Control while producing identical inference results.
    """

    def __init__(self, weights_path: Path, label_map_path: Path):
        self.weights_path = Path(weights_path)
        self.label_map_path = Path(label_map_path)
        self.weights: dict[str, np.ndarray] = {}
        self.label_map: dict[str, str] = {}
        self.num_heads = 4
        self.bn_epsilon = 1e-3
        self.ln_epsilon = 1e-6
        self._load_label_map()
        self._load_weights()

    def _load_label_map(self) -> None:
        if self.label_map_path.exists():
            try:
                with open(self.label_map_path, "r", encoding="utf-8") as f:
                    self.label_map = json.load(f)
            except Exception as e:
                print(f"[NumpyTransformerSignEngine] Failed to load label map: {e}")

    def _load_weights(self) -> None:
        if h5py is None:
            print("[NumpyTransformerSignEngine] h5py is not installed.")
            return
        if not self.weights_path.exists():
            print(f"[NumpyTransformerSignEngine] No weights found at {self.weights_path}")
            return
        try:
            with zipfile.ZipFile(self.weights_path, "r") as zf:
                cfg = json.loads(zf.read("config.json").decode("utf-8"))
                for layer in cfg.get("config", {}).get("layers", []):
                    lc = layer.get("config", {})
                    if layer.get("class_name") == "BatchNormalization" and "epsilon" in lc:
                        self.bn_epsilon = float(lc["epsilon"])
                    elif layer.get("class_name") == "TransformerBlock" and "num_heads" in lc:
                        self.num_heads = int(lc["num_heads"])
                h5_bytes = zf.read("model.weights.h5")

            loaded: dict[str, np.ndarray] = {}
            with h5py.File(io.BytesIO(h5_bytes), "r") as hf:
                def collect(name: str, obj: object) -> None:
                    if isinstance(obj, h5py.Dataset) and name.startswith("layers/"):
                        loaded[name] = np.array(obj, dtype=np.float32)

                hf.visititems(collect)

            required = (
                "layers/conv1d/vars/0",
                "layers/conv1d_1/vars/0",
                "layers/positional_embedding/position_embedding/vars/0",
                "layers/transformer_block/att/query_dense/vars/0",
                "layers/transformer_block_1/att/query_dense/vars/0",
                "layers/dense/vars/0",
                "layers/dense_1/vars/0",
            )
            missing = [k for k in required if k not in loaded]
            if missing:
                raise KeyError(f"Missing weight tensors: {missing}")

            self.weights = loaded
            print(
                f"[NumpyTransformerSignEngine] Loaded {len(self.weights)} weight tensors "
                f"from {self.weights_path} (no TensorFlow required)"
            )
        except Exception as e:
            print(f"[NumpyTransformerSignEngine] Failed to load .keras archive: {e}")
            self.weights = {}

    @property
    def is_ready(self) -> bool:
        return bool(self.weights) and bool(self.label_map)

    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(x, 0.0)

    @staticmethod
    def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
        shifted = x - np.max(x, axis=axis, keepdims=True)
        exp = np.exp(shifted)
        return exp / np.sum(exp, axis=axis, keepdims=True)

    @staticmethod
    def _conv1d_same_relu(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray) -> np.ndarray:
        # x: (T, Cin), kernel: (K, Cin, Cout), bias: (Cout,)
        k = kernel.shape[0]
        pad_left = (k - 1) // 2
        pad_right = k - 1 - pad_left
        padded = np.pad(x, ((pad_left, pad_right), (0, 0)), mode="constant")
        out = np.zeros((x.shape[0], kernel.shape[2]), dtype=np.float32)
        for i in range(k):
            out += padded[i : i + x.shape[0]] @ kernel[i]
        return np.maximum(out + bias, 0.0)

    def _batch_norm(self, x: np.ndarray, prefix: str) -> np.ndarray:
        gamma = self.weights[f"{prefix}/vars/0"]
        beta = self.weights[f"{prefix}/vars/1"]
        mean = self.weights[f"{prefix}/vars/2"]
        var = self.weights[f"{prefix}/vars/3"]
        return gamma * (x - mean) / np.sqrt(var + self.bn_epsilon) + beta

    def _layer_norm(self, x: np.ndarray, prefix: str) -> np.ndarray:
        gamma = self.weights[f"{prefix}/vars/0"]
        beta = self.weights[f"{prefix}/vars/1"]
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        return gamma * (x - mean) / np.sqrt(var + self.ln_epsilon) + beta

    def _transformer_block(self, x: np.ndarray, prefix: str) -> np.ndarray:
        att = f"{prefix}/att"
        wq = self.weights[f"{att}/query_dense/vars/0"]
        bq = self.weights[f"{att}/query_dense/vars/1"]
        wk = self.weights[f"{att}/key_dense/vars/0"]
        bk = self.weights[f"{att}/key_dense/vars/1"]
        wv = self.weights[f"{att}/value_dense/vars/0"]
        bv = self.weights[f"{att}/value_dense/vars/1"]
        wo = self.weights[f"{att}/output_dense/vars/0"]
        bo = self.weights[f"{att}/output_dense/vars/1"]

        q = np.einsum("te,ehd->thd", x, wq) + bq
        k = np.einsum("se,ehd->shd", x, wk) + bk
        v = np.einsum("se,ehd->shd", x, wv) + bv

        scale = np.sqrt(float(q.shape[-1]))
        scores = np.einsum("thd,shd->hts", q, k) / scale
        attn_weights = self._softmax(scores, axis=-1)
        attn_ctx = np.einsum("hts,shd->thd", attn_weights, v)
        attn_out = np.einsum("thd,hde->te", attn_ctx, wo) + bo

        out1 = self._layer_norm(x + attn_out, f"{prefix}/layernorm1")

        w1 = self.weights[f"{prefix}/ffn/layers/dense/vars/0"]
        b1 = self.weights[f"{prefix}/ffn/layers/dense/vars/1"]
        w2 = self.weights[f"{prefix}/ffn/layers/dense_1/vars/0"]
        b2 = self.weights[f"{prefix}/ffn/layers/dense_1/vars/1"]
        ffn_out = self._relu(out1 @ w1 + b1) @ w2 + b2

        return self._layer_norm(out1 + ffn_out, f"{prefix}/layernorm2")

    def predict_proba(self, sequence: np.ndarray) -> np.ndarray:
        """Return full probability vector over all classes (shape: [num_classes])."""
        if not self.is_ready:
            return np.zeros((max(1, len(self.label_map)),), dtype=np.float32)
        x = sequence.astype(np.float32)
        x = self._conv1d_same_relu(
            x, self.weights["layers/conv1d/vars/0"], self.weights["layers/conv1d/vars/1"]
        )
        x = self._batch_norm(x, "layers/batch_normalization")
        x = self._conv1d_same_relu(
            x, self.weights["layers/conv1d_1/vars/0"], self.weights["layers/conv1d_1/vars/1"]
        )
        x = self._batch_norm(x, "layers/batch_normalization_1")
        x = x + self.weights["layers/positional_embedding/position_embedding/vars/0"]
        x = self._transformer_block(x, "layers/transformer_block")
        x = self._transformer_block(x, "layers/transformer_block_1")
        x = np.mean(x, axis=0)
        x = self._relu(x @ self.weights["layers/dense/vars/0"] + self.weights["layers/dense/vars/1"])
        logits = x @ self.weights["layers/dense_1/vars/0"] + self.weights["layers/dense_1/vars/1"]
        return self._softmax(logits, axis=-1).astype(np.float32)

    def predict(self, sequence: np.ndarray) -> Tuple[str, float]:
        if not self.is_ready:
            return "unknown", 0.0
        try:
            probs = self.predict_proba(sequence)
            max_idx = int(np.argmax(probs))
            confidence = float(probs[max_idx])
            label = self.label_map.get(str(max_idx), "unknown")
            return label, confidence
        except Exception as e:
            print(f"[NumpyTransformerSignEngine] Inference error: {e}")
            return "error", 0.0


class MockSignEngine(BaseSignEngine):
    """Deterministic fallback mock engine for testing without weights."""

    def __init__(self, labels: list[str] | None = None):
        self.labels = labels or ["hello", "thank you", "yes", "no", "help", "water", "stop"]

    def predict(self, sequence: np.ndarray) -> Tuple[str, float]:
        seed = int(np.abs(sequence).sum() * 1000) % len(self.labels)
        return self.labels[seed], 0.85
