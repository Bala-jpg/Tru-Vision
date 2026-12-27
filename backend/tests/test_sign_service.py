"""Unit tests for gesture analyzer, static pose classifier, recognition modes,
unknown gesture rejection, and isolated-sign temporal resampling.
"""

import numpy as np

from app.services.gesture_analyzer import MotionAnalyzer, StaticPoseClassifier
from app.services.sign_engine import BaseSignEngine, MockSignEngine
from app.services.sign_service import SignService, resample_to_window


def make_hand(wrist=(0.0, 0.0, 0.0), ext_factor=1.0) -> np.ndarray:
    """Generate a synthetic 21x3 hand landmark array."""
    hand = np.zeros((21, 3), dtype=np.float32)
    hand[0] = wrist

    hand[1] = [0.1, -0.1, 0.0]
    hand[2] = [0.2, -0.2, 0.0]
    hand[3] = [0.3, -0.3, 0.0]
    hand[4] = [0.4 * ext_factor, -0.4 * ext_factor, 0.0]

    hand[5] = [0.1, -0.3, 0.0]
    hand[6] = [0.12, -0.5, 0.0]
    hand[7] = [0.13, -0.65, 0.0]
    hand[8] = [0.14, -0.85 * ext_factor, 0.0]

    hand[9] = [0.0, -0.3, 0.0]
    hand[10] = [0.0, -0.55, 0.0]
    hand[11] = [0.0, -0.7, 0.0]
    hand[12] = [0.0, -0.9 * ext_factor, 0.0]

    hand[13] = [-0.1, -0.3, 0.0]
    hand[14] = [-0.12, -0.5, 0.0]
    hand[15] = [-0.13, -0.65, 0.0]
    hand[16] = [-0.14, -0.85 * ext_factor, 0.0]

    hand[17] = [-0.2, -0.25, 0.0]
    hand[18] = [-0.22, -0.4, 0.0]
    hand[19] = [-0.23, -0.55, 0.0]
    hand[20] = [-0.24, -0.7 * ext_factor, 0.0]

    return hand


class FixedProbaEngine(BaseSignEngine):
    def __init__(self, probs: list[float], labels: dict[str, str]):
        self._probs = np.asarray(probs, dtype=np.float32)
        self.label_map = labels

    @property
    def is_ready(self) -> bool:
        return True

    def predict_proba(self, sequence: np.ndarray) -> np.ndarray:
        return self._probs

    def predict(self, sequence: np.ndarray) -> tuple[str, float]:
        idx = int(np.argmax(self._probs))
        return self.label_map[str(idx)], float(self._probs[idx])


def test_motion_analyzer_velocity() -> None:
    zero_seq = np.zeros((30, 126), dtype=np.float32)
    assert MotionAnalyzer.compute_motion_energy(zero_seq) == 0.0
    assert MotionAnalyzer.active_frame_ratio(zero_seq) == 0.0

    dynamic_seq = np.zeros((30, 126), dtype=np.float32)
    for i in range(30):
        dynamic_seq[i, :] = float(i + 1) * 0.1
    assert MotionAnalyzer.compute_motion_energy(dynamic_seq) > 0.5
    assert MotionAnalyzer.active_frame_ratio(dynamic_seq) == 1.0


def test_static_pose_open_hand() -> None:
    frame = np.zeros(126, dtype=np.float32)
    frame[63:] = make_hand(ext_factor=1.0).reshape(-1)
    result = StaticPoseClassifier.classify_frame(frame)
    assert result is not None
    assert result[0] == "open hand"
    assert result[1] >= 0.90


def test_static_pose_fist() -> None:
    frame = np.zeros(126, dtype=np.float32)
    frame[63:] = make_hand(ext_factor=0.3).reshape(-1)
    result = StaticPoseClassifier.classify_frame(frame)
    assert result is not None
    assert result[0] in ("fist", "thumbs up")
    assert result[1] >= 0.85


def test_recognition_modes_and_static_does_not_override_transformer() -> None:
    service = SignService(engine_type="mock", default_mode="transformer_only")
    service.set_engine(
        FixedProbaEngine(
            probs=[0.02, 0.91, 0.07],
            labels={"0": "idle", "1": "thankyou", "2": "hello"},
        )
    )

    open_hand = np.zeros(126, dtype=np.float32)
    open_hand[63:] = make_hand(ext_factor=1.0).reshape(-1)
    static_batch = [open_hand.tolist() for _ in range(30)]

    # Default transformer_only: StaticPoseClassifier does NOT intercept even at 0 motion energy
    tx_res = service.predict_detailed(static_batch, mode="transformer_only")
    assert tx_res["state"] == "RECOGNIZED"
    assert tx_res["accepted"] is True
    assert tx_res["label"] == "thankyou"
    assert tx_res["source"] == "transformer"

    # Debug mode: runs both independently, records disagreement, never overrides ISL output
    dbg_res = service.predict_detailed(static_batch, mode="debug")
    assert dbg_res["label"] == "thankyou"
    assert dbg_res["static_pose"]["label"] == "open hand"
    assert dbg_res["disagreement"] is True

    # Static-only mode: independent general-purpose static gesture recognition
    st_res = service.predict_detailed(static_batch, mode="static_only")
    assert st_res["label"] == "open hand"
    assert st_res["source"] == "static_pose"

    # Legacy hybrid mode: preserves old behavior for benchmarking
    hy_res = service.predict_detailed(static_batch, mode="hybrid")
    assert hy_res["label"] == "open hand"
    assert hy_res["source"] == "static_pose"


def test_unknown_gesture_rejection_confidence_and_margin() -> None:
    service = SignService(engine_type="mock", default_mode="transformer_only")
    frame = [0.2] * 126
    batch = [frame for _ in range(30)]

    # Low confidence rejected (< 0.80)
    service.set_engine(
        FixedProbaEngine([0.05, 0.65, 0.30], {"0": "idle", "1": "hello", "2": "thankyou"})
    )
    res_low_conf = service.predict_detailed(batch, min_confidence=0.80, min_margin=0.15)
    assert res_low_conf["state"] == "UNKNOWN"
    assert res_low_conf["accepted"] is False
    assert res_low_conf["rejection_reason"] == "low_confidence"

    # Low margin rejected (0.81 - 0.14? No: 0.52 - 0.45 -> use custom threshold to isolate margin)
    service.set_engine(
        FixedProbaEngine([0.0, 0.52, 0.48], {"0": "idle", "1": "hello", "2": "thankyou"})
    )
    res_low_margin = service.predict_detailed(batch, min_confidence=0.50, min_margin=0.15)
    assert res_low_margin["state"] == "UNKNOWN"
    assert res_low_margin["accepted"] is False
    assert res_low_margin["rejection_reason"] == "low_margin"

    # Idle/empty sequence rejected with NO_HAND
    zero_batch = [[0.0] * 126 for _ in range(30)]
    res_empty = service.predict_detailed(zero_batch)
    assert res_empty["state"] == "NO_HAND"
    assert res_empty["accepted"] is False


def test_resample_to_window_long_and_short_sequences() -> None:
    short_seq = [[float(i + 1)] * 126 for i in range(10)]
    padded = resample_to_window(short_seq, target_len=30)
    assert padded.shape == (30, 126)
    assert np.all(padded[0] == 1.0)
    assert np.all(padded[9] == 10.0)
    assert np.all(padded[10:] == 0.0)

    long_seq = [[float(i + 1)] * 126 for i in range(60)]
    sampled = resample_to_window(long_seq, target_len=30)
    assert sampled.shape == (30, 126)
    assert sampled[0, 0] == 1.0
    assert sampled[-1, 0] == 60.0


def test_mock_engine_fallback_compatibility() -> None:
    service = SignService(engine_type="mock", default_mode="transformer_only")
    service.set_engine(MockSignEngine(["wave", "greeting"]))
    batch = [[0.1] * 126 for _ in range(30)]
    res = service.predict_detailed(batch)
    assert res["label"] in ("wave", "greeting")
    assert res["accepted"] is True
