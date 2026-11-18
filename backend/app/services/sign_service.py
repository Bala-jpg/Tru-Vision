"""Unified SignService coordinating gesture analysis, static pose classification,
and neural sequence engines.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import numpy as np

from app.services.gesture_analyzer import MotionAnalyzer, StaticPoseClassifier
from app.services.sign_engine import (
    BaseSignEngine,
    LSTMSignEngine,
    MockSignEngine,
    TransformerSignEngine,
)


class SignService:
    """Coordinates real-time sign recognition with motion energy gating,
    static pose extraction, and pluggable neural sequence engines.
    """

    def __init__(self, engine_type: str | None = None):
        base_dir = Path(__file__).resolve().parent.parent.parent
        self.weights_dir = base_dir / "ml" / "sign_model" / "weights"
        self.label_map_path = base_dir / "ml" / "data" / "label_map.json"

        # Allow selecting engine via parameter or env var: "transformer", "lstm", or "mock"
        chosen_engine = engine_type or os.getenv("TRUVISION_SIGN_ENGINE", "lstm").lower()
        self.engine: BaseSignEngine = self._init_engine(chosen_engine)
        self.label_map = getattr(self.engine, "label_map", {})

    def _init_engine(self, engine_type: str) -> BaseSignEngine:
        transformer_weights = self.weights_dir / "sign_transformer_model.keras"
        transformer_labels = self.weights_dir / "transformer_label_map.json"
        lstm_weights = self.weights_dir / "sign_lstm_model.h5"

        # Default to Transformer if weights exist or if explicitly requested
        if engine_type == "transformer" or transformer_weights.exists():
            transformer_engine = TransformerSignEngine(transformer_weights, transformer_labels)
            if transformer_engine.is_ready:
                print("[SignService] Active engine: TransformerSignEngine (1D-CNN + Transformer)")
                return transformer_engine
            print("[SignService] Transformer weights not ready; falling back to LSTM.")

        # Fallback: LSTM engine
        lstm_engine = LSTMSignEngine(lstm_weights, self.label_map_path)
        if lstm_engine.is_ready:
            print("[SignService] Active engine: LSTMSignEngine")
            return lstm_engine

        print("[SignService] Neural weights unavailable. Active engine: MockSignEngine")
        return MockSignEngine()

    def set_engine(self, engine: BaseSignEngine) -> None:
        """Switch active engine dynamically at runtime."""
        self.engine = engine
        self.label_map = getattr(engine, "label_map", {})

    def predict(self, landmarks_sequence: list) -> Tuple[str, float]:
        """Classify a 30-frame sequence of landmarks (expected shape: [30, 126]).

        Pipeline:
        1. Check active hand ratio (suppress empty/no-hand sequences).
        2. Analyze motion energy:
           - Low motion: Evaluate static pose geometry (Open Palm, Thumbs Up, Fist, Peace).
             If no static pose matches, return 'idle' (prevents LSTM hallucinations).
           - High motion: Delegate to active neural sequence engine (LSTM or Transformer).
        """
        if not landmarks_sequence:
            return "unknown", 0.0

        target_len = 30
        seq_len = len(landmarks_sequence)
        padding_dims = len(landmarks_sequence[0]) if seq_len > 0 else 126

        if seq_len < target_len:
            padding = [[0.0] * padding_dims] * (target_len - seq_len)
            seq_list = landmarks_sequence + padding
        else:
            seq_list = landmarks_sequence[:target_len]

        seq_array = np.array(seq_list, dtype=np.float32)

        # 1. Active Frame Gate: at least 30% of frames must contain active hand landmarks
        active_ratio = MotionAnalyzer.active_frame_ratio(seq_array)
        if active_ratio < 0.30:
            return "idle", 0.0

        # 2. Check Static Pose First:
        # Hand shape (open palm, thumbs up, etc.) is geometrically invariant to slight translation/sensor jitter.
        active_frames = [f for f in seq_array if np.any(f != 0.0)]
        latest_frame = active_frames[-1] if active_frames else seq_array[-1]
        static_result = StaticPoseClassifier.classify_frame(latest_frame)
        if static_result:
            pose_name, pose_conf = static_result
            return pose_name, pose_conf

        # 3. Motion Energy Gate: measure displacement across frames
        motion_energy = MotionAnalyzer.compute_motion_energy(seq_array)

        # If motion is below dynamic threshold (~0.45) and no static pose matched,
        # the hand is either stationary or resting (suppresses Bi-LSTM hallucinations).
        if motion_energy < 0.45:
            return "idle", 0.0

        # 4. Dynamic Motion: Delegate to neural sequence engine
        label, conf = self.engine.predict(seq_array)
        if label == "idle":
            return "idle", 0.0
        return label, conf
