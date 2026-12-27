"""Unified SignService coordinating configurable recognition modes, unknown gesture
rejection, isolated-sign temporal resampling, and pluggable neural sequence engines.

TruVision 2.0 Stage A modes:
- `transformer_only` (default): StaticPoseClassifier never intercepts ISL predictions.
- `static_only`: Independent general-purpose static gesture recognition.
- `debug`: Runs both independently, records disagreements, never lets static override ISL.
- `hybrid`: Legacy benchmark mode retained for offline/A-B comparison only.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from app.config import settings
from app.services.gesture_analyzer import MotionAnalyzer, StaticPoseClassifier
from app.services.sign_engine import (
    BaseSignEngine,
    LSTMSignEngine,
    MockSignEngine,
    NumpyTransformerSignEngine,
    TransformerSignEngine,
)

VALID_MODES = ("transformer_only", "static_only", "debug", "hybrid")


def resample_to_window(sequence: list | np.ndarray, target_len: int = 30) -> np.ndarray:
    """Training-compatible resampling matching `preprocessor.py:pad_or_sample()`.

    - Strips leading all-zero frames so active signing starts at frame 0 (matching
      `processed.npz`, where zero-padding is always trailing).
    - Sequences >= target_len: uniformly sample `target_len` indices across the full clip.
    - Sequences < target_len: zero-pad at the trailing end.
    """
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((target_len, 126), dtype=np.float32)
    feat_dim = arr.shape[1]

    # Align leading active frame to index 0 (trim leading empty frames only)
    active_idx = np.where(np.any(arr != 0.0, axis=1))[0]
    if len(active_idx) == 0:
        return np.zeros((target_len, feat_dim), dtype=np.float32)
    first_active = int(active_idx[0])
    if first_active > 0:
        arr = arr[first_active:]

    if arr.shape[0] >= target_len:
        indices = np.linspace(0, arr.shape[0] - 1, target_len).round().astype(int)
        return arr[indices].astype(np.float32)
    result = np.zeros((target_len, feat_dim), dtype=np.float32)
    result[: arr.shape[0]] = arr
    return result


class SignService:
    """Coordinates real-time sign recognition with configurable modes and unknown rejection."""

    def __init__(self, engine_type: str | None = None, default_mode: str | None = None):
        base_dir = Path(__file__).resolve().parent.parent.parent
        self.weights_dir = base_dir / "ml" / "sign_model" / "weights"
        self.label_map_path = base_dir / "ml" / "data" / "label_map.json"

        chosen_engine = engine_type or os.getenv("TRUVISION_SIGN_ENGINE", "lstm").lower()
        env_tx_only = os.getenv("TRUVISION_TRANSFORMER_ONLY", "").lower() in ("1", "true", "yes")
        configured_mode = (default_mode or settings.SIGN_RECOGNITION_MODE).lower()
        if env_tx_only:
            configured_mode = "transformer_only"
        self.default_mode = configured_mode if configured_mode in VALID_MODES else "transformer_only"
        self.transformer_only = self.default_mode == "transformer_only"

        self.min_confidence = float(settings.SIGN_MIN_CONFIDENCE)
        self.min_margin = float(settings.SIGN_MIN_MARGIN)
        self.min_active_ratio = float(settings.SIGN_ACTIVE_FRAME_RATIO)
        self.motion_energy_threshold = float(settings.SIGN_MOTION_ENERGY_THRESHOLD)
        self.model_version = settings.SIGN_MODEL_VERSION
        self.feature_schema = settings.SIGN_FEATURE_SCHEMA

        self.engine: BaseSignEngine = self._init_engine(chosen_engine)
        self.label_map = getattr(self.engine, "label_map", {})

    def _init_engine(self, engine_type: str) -> BaseSignEngine:
        transformer_weights = self.weights_dir / "sign_transformer_model.keras"
        transformer_labels = self.weights_dir / "transformer_label_map.json"
        lstm_weights = self.weights_dir / "sign_lstm_model.h5"

        if engine_type == "mock":
            return MockSignEngine()

        # Default to Transformer if weights exist or explicitly requested
        if engine_type == "transformer" or transformer_weights.exists():
            transformer_engine = TransformerSignEngine(transformer_weights, transformer_labels)
            if transformer_engine.is_ready:
                print("[SignService] Active engine: TransformerSignEngine (1D-CNN + Transformer)")
                return transformer_engine

            # Zero-TensorFlow fallback (avoids unsigned DLL blocks under Windows Application Control)
            numpy_engine = NumpyTransformerSignEngine(transformer_weights, transformer_labels)
            if numpy_engine.is_ready:
                print(
                    "[SignService] Active engine: NumpyTransformerSignEngine "
                    "(1D-CNN + Transformer via pure NumPy)"
                )
                return numpy_engine
            print("[SignService] Transformer weights not ready; falling back to LSTM.")

        lstm_engine = LSTMSignEngine(lstm_weights, self.label_map_path)
        if lstm_engine.is_ready:
            print("[SignService] Active engine: LSTMSignEngine")
            return lstm_engine

        print("[SignService] WARNING: Neural weights unavailable. Active engine: MockSignEngine")
        return MockSignEngine()

    def set_engine(self, engine: BaseSignEngine) -> None:
        """Switch active engine dynamically at runtime."""
        self.engine = engine
        self.label_map = getattr(engine, "label_map", {})

    def _top_k_predictions(
        self, seq_array: np.ndarray, k: int = 5
    ) -> Tuple[str, float, float, List[Dict[str, Any]]]:
        """Run active neural engine and return (top1_label, top1_conf, margin, top_k_list)."""
        if hasattr(self.engine, "predict_proba") and getattr(self.engine, "is_ready", False):
            probs = np.asarray(self.engine.predict_proba(seq_array), dtype=np.float32)
            if probs.size > 0:
                order = np.argsort(probs)[::-1][:k]
                top_k = [
                    {
                        "label": self.label_map.get(str(int(idx)), "unknown"),
                        "confidence": float(probs[int(idx)]),
                    }
                    for idx in order
                ]
                top1_conf = top_k[0]["confidence"]
                top2_conf = top_k[1]["confidence"] if len(top_k) > 1 else 0.0
                return top_k[0]["label"], top1_conf, float(top1_conf - top2_conf), top_k

        label, conf = self.engine.predict(seq_array)
        conf_f = float(conf)
        return label, conf_f, conf_f, [{"label": label, "confidence": conf_f}]

    def _validate_neural_prediction(
        self,
        label: str,
        conf: float,
        margin: float,
        min_confidence: float,
        min_margin: float,
    ) -> Tuple[str, bool, str | None]:
        """Apply explicit unknown-gesture rejection and return (state, accepted, rejection_reason)."""
        if label in ("idle", "unknown", "error"):
            return ("IDLE" if label == "idle" else "UNKNOWN"), False, f"{label}_class"
        if conf < min_confidence:
            return "UNKNOWN", False, "low_confidence"
        if margin < min_margin:
            return "UNKNOWN", False, "low_margin"
        return "RECOGNIZED", True, None

    def predict_detailed(
        self,
        landmarks_sequence: list,
        mode: str | None = None,
        transformer_only: bool | None = None,
        isolated_capture: bool = False,
        min_confidence: float | None = None,
        min_margin: float | None = None,
    ) -> Dict[str, Any]:
        """Classify a landmark sequence and return full v2 diagnostic telemetry."""
        t0 = time.perf_counter()

        if transformer_only is True:
            active_mode = "transformer_only"
        elif mode and mode.lower() in VALID_MODES:
            active_mode = mode.lower()
        else:
            active_mode = self.default_mode

        conf_thresh = self.min_confidence if min_confidence is None else float(min_confidence)
        margin_thresh = self.min_margin if min_margin is None else float(min_margin)

        if not landmarks_sequence:
            return {
                "label": "no_hand",
                "confidence": 0.0,
                "margin": 0.0,
                "state": "NO_HAND",
                "accepted": False,
                "rejection_reason": "empty_sequence",
                "source": "empty",
                "mode": active_mode,
                "top3": [],
                "top5": [],
                "static_pose": None,
                "disagreement": False,
                "motion_energy": 0.0,
                "active_ratio": 0.0,
                "inference_ms": (time.perf_counter() - t0) * 1000.0,
                "transformer_only": active_mode == "transformer_only",
                "isolated_capture": isolated_capture,
                "engine": type(self.engine).__name__,
                "model_version": self.model_version,
                "feature_schema": self.feature_schema,
                "feature_dim": 126,
            }

        seq_array = (
            resample_to_window(landmarks_sequence, target_len=30)
            if isolated_capture
            else resample_to_window(landmarks_sequence[-30:], target_len=30)
        )
        feat_dim = int(seq_array.shape[1])
        active_ratio = MotionAnalyzer.active_frame_ratio(seq_array)
        motion_energy = MotionAnalyzer.compute_motion_energy(seq_array)

        active_frames = [f for f in seq_array if np.any(f != 0.0)]
        latest_frame = active_frames[-1] if active_frames else seq_array[-1]
        static_result = StaticPoseClassifier.classify_frame(latest_frame)
        static_info = (
            {"label": static_result[0], "confidence": float(static_result[1])}
            if static_result is not None
            else None
        )

        # Gate 1: No active hands
        if active_ratio < self.min_active_ratio:
            return {
                "label": "idle",
                "confidence": 0.0,
                "margin": 0.0,
                "state": "NO_HAND",
                "accepted": False,
                "rejection_reason": "no_hands",
                "source": "idle_active_gate",
                "mode": active_mode,
                "top3": [],
                "top5": [],
                "static_pose": static_info,
                "disagreement": False,
                "motion_energy": float(motion_energy),
                "active_ratio": float(active_ratio),
                "inference_ms": (time.perf_counter() - t0) * 1000.0,
                "transformer_only": active_mode == "transformer_only",
                "isolated_capture": isolated_capture,
                "engine": type(self.engine).__name__,
                "model_version": self.model_version,
                "feature_schema": self.feature_schema,
                "feature_dim": feat_dim,
            }

        disagreement = False
        top5: List[Dict[str, Any]] = []
        margin = 0.0

        if active_mode == "static_only":
            if static_result is not None:
                label, conf = static_result[0], float(static_result[1])
                state, accepted, reason, source = "RECOGNIZED", True, None, "static_pose"
                margin = conf
            else:
                label, conf = "unknown", 0.0
                state, accepted, reason, source = "UNKNOWN", False, "no_static_match", "static_pose"

        elif active_mode in ("transformer_only", "debug"):
            model_label, model_conf, margin, top5 = self._top_k_predictions(seq_array, k=5)
            state, accepted, reason = self._validate_neural_prediction(
                model_label, model_conf, margin, conf_thresh, margin_thresh
            )
            label = model_label if accepted else ("idle" if state == "IDLE" else "unknown")
            conf = model_conf if accepted else model_conf
            source = "transformer" if accepted else ("idle_model" if state == "IDLE" else "unknown_rejected")
            if active_mode == "debug" and static_result is not None:
                disagreement = static_result[0] != model_label

        else:
            # Legacy benchmark "hybrid" mode (not default)
            model_label, model_conf, margin, top5 = self._top_k_predictions(seq_array, k=5)
            if motion_energy < self.motion_energy_threshold:
                if static_result is not None:
                    label, conf = static_result[0], float(static_result[1])
                    state, accepted, reason, source = "RECOGNIZED", True, None, "static_pose"
                    disagreement = label != model_label
                else:
                    label, conf = "idle", 0.0
                    state, accepted, reason, source = "IDLE", False, "insufficient_motion", "idle_motion_gate"
            else:
                state, accepted, reason = self._validate_neural_prediction(
                    model_label, model_conf, margin, conf_thresh, margin_thresh
                )
                label = model_label if accepted else ("idle" if state == "IDLE" else "unknown")
                conf = model_conf
                source = "transformer" if accepted else ("idle_model" if state == "IDLE" else "unknown_rejected")

        return {
            "label": label,
            "confidence": float(conf),
            "margin": float(margin),
            "state": state,
            "accepted": accepted,
            "rejection_reason": reason,
            "source": source,
            "mode": active_mode,
            "top3": top5[:3],
            "top5": top5,
            "static_pose": static_info,
            "disagreement": disagreement,
            "motion_energy": float(motion_energy),
            "active_ratio": float(active_ratio),
            "inference_ms": (time.perf_counter() - t0) * 1000.0,
            "transformer_only": active_mode == "transformer_only",
            "isolated_capture": isolated_capture,
            "engine": type(self.engine).__name__,
            "model_version": self.model_version,
            "feature_schema": self.feature_schema,
            "feature_dim": feat_dim,
        }

    def predict(self, landmarks_sequence: list) -> Tuple[str, float]:
        """Backwards-compatible prediction returning (label, confidence)."""
        result = self.predict_detailed(landmarks_sequence)
        return result["label"], result["confidence"]
