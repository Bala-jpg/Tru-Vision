"""Unit tests for gesture analyzer, static pose classifier, and pluggable sign service."""

import numpy as np
import pytest

from app.services.gesture_analyzer import MotionAnalyzer, StaticPoseClassifier
from app.services.sign_engine import MockSignEngine
from app.services.sign_service import SignService


def make_hand(wrist=(0.0, 0.0, 0.0), ext_factor=1.0) -> np.ndarray:
    """Generate a synthetic 21x3 hand landmark array."""
    hand = np.zeros((21, 3), dtype=np.float32)
    hand[0] = wrist

    # Thumb: 1, 2, 3, 4
    hand[1] = [0.1, -0.1, 0.0]
    hand[2] = [0.2, -0.2, 0.0]
    hand[3] = [0.3, -0.3, 0.0]
    hand[4] = [0.4 * ext_factor, -0.4 * ext_factor, 0.0]

    # Fingers (MCP, PIP, DIP, Tip)
    # Index: 5, 6, 7, 8
    hand[5] = [0.1, -0.3, 0.0]
    hand[6] = [0.12, -0.5, 0.0]
    hand[7] = [0.13, -0.65, 0.0]
    hand[8] = [0.14, -0.85 * ext_factor, 0.0]

    # Middle: 9, 10, 11, 12
    hand[9] = [0.0, -0.3, 0.0]
    hand[10] = [0.0, -0.55, 0.0]
    hand[11] = [0.0, -0.7, 0.0]
    hand[12] = [0.0, -0.9 * ext_factor, 0.0]

    # Ring: 13, 14, 15, 16
    hand[13] = [-0.1, -0.3, 0.0]
    hand[14] = [-0.12, -0.5, 0.0]
    hand[15] = [-0.13, -0.65, 0.0]
    hand[16] = [-0.14, -0.85 * ext_factor, 0.0]

    # Pinky: 17, 18, 19, 20
    hand[17] = [-0.2, -0.25, 0.0]
    hand[18] = [-0.22, -0.4, 0.0]
    hand[19] = [-0.23, -0.55, 0.0]
    hand[20] = [-0.24, -0.7 * ext_factor, 0.0]

    return hand


def test_motion_analyzer_velocity() -> None:
    # Zero sequence has 0 velocity
    zero_seq = np.zeros((30, 126), dtype=np.float32)
    assert MotionAnalyzer.compute_motion_energy(zero_seq) == 0.0
    assert MotionAnalyzer.active_frame_ratio(zero_seq) == 0.0

    # Dynamic sequence has high velocity
    dynamic_seq = np.zeros((30, 126), dtype=np.float32)
    for i in range(30):
        dynamic_seq[i, :] = float(i + 1) * 0.1
    energy = MotionAnalyzer.compute_motion_energy(dynamic_seq)
    assert energy > 0.5
    assert MotionAnalyzer.active_frame_ratio(dynamic_seq) == 1.0


def test_static_pose_open_hand() -> None:
    hand = make_hand(ext_factor=1.0)
    frame = np.zeros(126, dtype=np.float32)
    frame[63:] = hand.reshape(-1)  # Right hand

    result = StaticPoseClassifier.classify_frame(frame)
    assert result is not None
    label, conf = result
    assert label == "open hand"
    assert conf >= 0.90


def test_static_pose_fist() -> None:
    hand = make_hand(ext_factor=0.3)  # Curled tips
    frame = np.zeros(126, dtype=np.float32)
    frame[63:] = hand.reshape(-1)

    result = StaticPoseClassifier.classify_frame(frame)
    assert result is not None
    label, conf = result
    assert label in ("fist", "thumbs up")
    assert conf >= 0.85


def test_sign_service_motion_gate_and_pluggable_engine() -> None:
    service = SignService(engine_type="mock")
    service.set_engine(MockSignEngine(["wave", "greeting"]))

    # 1. Idle/Empty sequence returns idle
    zero_batch = [[0.0] * 126 for _ in range(30)]
    label, conf = service.predict(zero_batch)
    assert label == "idle"
    assert conf == 0.0

    # 2. Static open palm sequence returns open hand without querying dynamic engine
    open_hand_frame = np.zeros(126, dtype=np.float32)
    open_hand_frame[63:] = make_hand(ext_factor=1.0).reshape(-1)
    static_batch = [open_hand_frame.tolist() for _ in range(30)]

    label, conf = service.predict(static_batch)
    assert label == "open hand"
    assert conf >= 0.90

    # 3. Dynamic sequence without static pose delegates to engine
    dynamic_batch = []
    for i in range(30):
        frame = np.zeros(126, dtype=np.float32)
        # Create non-pose dynamic features with high motion energy
        frame[63:] = make_hand(ext_factor=0.6).reshape(-1)
        frame[63:126] += float(i) * 0.08
        dynamic_batch.append(frame.tolist())

    label, conf = service.predict(dynamic_batch)
    assert label in ("wave", "greeting")
    assert conf > 0.80
