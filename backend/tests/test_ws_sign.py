from fastapi.testclient import TestClient

from app.api import ws_sign
from app.main import app


def test_sign_websocket_accepts_30_frame_landmark_batch(monkeypatch) -> None:
    seen: list[list[list[float]]] = []

    def predict(sequence: list[list[float]]) -> tuple[str, float]:
        seen.append(sequence)
        return "hello", 0.91

    monkeypatch.setattr(ws_sign.sign_service, "predict", predict)
    frame = [0.25] * 126
    batch = [frame for _ in range(30)]

    with TestClient(app).websocket_connect("/ws/sign") as websocket:
        websocket.send_json({"landmarks": batch, "frame_count": 30, "timestamp": 42})
        response = websocket.receive_json()

    assert response["type"] == "prediction"
    assert response["sign"] == "hello"
    assert response["confidence"] == 0.91
    assert seen == [batch]


def test_sign_websocket_ignores_all_zero_idle_batch(monkeypatch) -> None:
    predict_called = []

    def predict(sequence: list[list[float]]) -> tuple[str, float]:
        predict_called.append(True)
        return "key", 0.75

    monkeypatch.setattr(ws_sign.sign_service, "predict", predict)
    zero_frame = [0.0] * 126
    zero_batch = [zero_frame for _ in range(30)]

    with TestClient(app).websocket_connect("/ws/sign") as websocket:
        websocket.send_json({"landmarks": zero_batch, "frame_count": 30, "timestamp": 42})
        assert len(predict_called) == 0
