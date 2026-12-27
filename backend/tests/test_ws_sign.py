from fastapi.testclient import TestClient

from app.api import ws_sign
from app.main import app


def test_sign_websocket_accepts_30_frame_landmark_batch(monkeypatch) -> None:
    seen: list[list[list[float]]] = []

    def predict_detailed(sequence, mode=None, transformer_only=None, isolated_capture=False, **_kw):
        seen.append(sequence)
        return {
            "label": "hello",
            "confidence": 0.91,
            "margin": 0.80,
            "state": "RECOGNIZED",
            "accepted": True,
            "rejection_reason": None,
            "source": "transformer",
            "mode": mode or "transformer_only",
            "top3": [{"label": "hello", "confidence": 0.91}],
            "top5": [{"label": "hello", "confidence": 0.91}],
            "static_pose": None,
            "disagreement": False,
            "motion_energy": 0.85,
            "active_ratio": 1.0,
            "inference_ms": 5.0,
            "transformer_only": True,
            "isolated_capture": isolated_capture,
            "engine": "NumpyTransformerSignEngine",
            "model_version": "v1-136c-cnn-transformer",
            "feature_schema": "v1_hand_only_126",
            "feature_dim": 126,
        }

    monkeypatch.setattr(ws_sign.sign_service, "predict_detailed", predict_detailed)
    frame = [0.25] * 126
    batch = [frame for _ in range(30)]

    with TestClient(app).websocket_connect("/ws/sign") as websocket:
        websocket.send_json({"landmarks": batch, "frame_count": 30, "timestamp": 42})
        response = websocket.receive_json()

    assert response["type"] == "prediction"
    assert response["sign"] == "hello"
    assert response["confidence"] == 0.91
    assert response["state"] == "RECOGNIZED"
    assert response["source"] == "transformer"
    assert seen == [batch]


def test_sign_websocket_rejects_unknown_and_emits_debug_only(monkeypatch) -> None:
    captured_modes: list[tuple[str | None, bool]] = []

    def predict_detailed(sequence, mode=None, transformer_only=None, isolated_capture=False, **_kw):
        captured_modes.append((mode, isolated_capture))
        return {
            "label": "unknown",
            "confidence": 0.42,
            "margin": 0.05,
            "state": "UNKNOWN",
            "accepted": False,
            "rejection_reason": "low_confidence",
            "source": "unknown_rejected",
            "mode": mode or "debug",
            "top3": [{"label": "goodmorning", "confidence": 0.42}],
            "top5": [{"label": "goodmorning", "confidence": 0.42}],
            "static_pose": {"label": "open hand", "confidence": 0.95},
            "disagreement": True,
            "motion_energy": 0.18,
            "active_ratio": 1.0,
            "inference_ms": 6.2,
            "transformer_only": False,
            "isolated_capture": isolated_capture,
            "engine": "NumpyTransformerSignEngine",
            "model_version": "v1-136c-cnn-transformer",
            "feature_schema": "v1_hand_only_126",
            "feature_dim": 126,
        }

    monkeypatch.setattr(ws_sign.sign_service, "predict_detailed", predict_detailed)
    frame = [0.25] * 126
    batch = [frame for _ in range(30)]

    with TestClient(app).websocket_connect("/ws/sign") as websocket:
        websocket.send_json(
            {
                "landmarks": batch,
                "frame_count": 30,
                "timestamp": 99,
                "mode": "debug",
                "debug": True,
                "isolated_capture": True,
            }
        )
        debug_msg = websocket.receive_json()

    assert captured_modes == [("debug", True)]
    assert debug_msg["type"] == "debug"
    assert debug_msg["state"] == "UNKNOWN"
    assert debug_msg["accepted"] is False
    assert debug_msg["rejection_reason"] == "low_confidence"
    assert debug_msg["disagreement"] is True


def test_sign_websocket_ignores_all_zero_idle_batch(monkeypatch) -> None:
    predict_called = []

    def predict_detailed(*_args, **_kwargs):
        predict_called.append(True)
        return {"accepted": False, "state": "NO_HAND"}

    monkeypatch.setattr(ws_sign.sign_service, "predict_detailed", predict_detailed)
    zero_frame = [0.0] * 126
    zero_batch = [zero_frame for _ in range(30)]

    with TestClient(app).websocket_connect("/ws/sign") as websocket:
        websocket.send_json({"landmarks": zero_batch, "frame_count": 30, "timestamp": 42})
        assert len(predict_called) == 0
