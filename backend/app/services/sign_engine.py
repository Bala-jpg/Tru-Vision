"""Sign recognition engine abstractions and model implementations."""

from __future__ import annotations

import abc
import json
import os
import random
from pathlib import Path
from typing import Tuple

import numpy as np

# Optional TensorFlow import
try:
    import tensorflow as tf
except ImportError:
    tf = None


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
            print("[LSTMSignEngine] TensorFlow is not installed.")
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
            print("[TransformerSignEngine] TensorFlow is not installed.")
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

    def predict(self, sequence: np.ndarray) -> Tuple[str, float]:
        if not self.is_ready:
            return "unknown", 0.0

        try:
            tensor = np.expand_dims(sequence.astype(np.float32), axis=0)
            predictions = self.model.predict(tensor, verbose=0)[0]
            max_idx = int(np.argmax(predictions))
            confidence = float(predictions[max_idx])
            label = self.label_map.get(str(max_idx), "unknown")
            return label, confidence
        except Exception as e:
            print(f"[TransformerSignEngine] Inference error: {e}")
            return "error", 0.0


class MockSignEngine(BaseSignEngine):
    """Deterministic fallback mock engine for testing without weights."""

    def __init__(self, labels: list[str] | None = None):
        self.labels = labels or ["hello", "thank you", "yes", "no", "help", "water", "stop"]

    def predict(self, sequence: np.ndarray) -> Tuple[str, float]:
        seed = int(np.abs(sequence).sum() * 1000) % len(self.labels)
        return self.labels[seed], 0.85
