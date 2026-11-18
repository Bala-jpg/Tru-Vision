import json
import numpy as np

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.services.gesture_analyzer import MotionAnalyzer
from app.services.sign_service import SignService

router = APIRouter()
sign_service = SignService()


@router.websocket("/ws/sign")
async def websocket_sign_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time sign language classification.
    Receives coordinate landmark sequences and returns predicted sign labels.
    """
    await websocket.accept()
    print("Sign recognition WebSocket connection established.")

    # Store sliding window of frames for continuous inference
    landmark_history = []

    try:
        while True:
            # Receive frame landmark data
            data = await websocket.receive_text()
            payload = json.loads(data)

            landmarks = payload.get("landmarks")
            if not landmarks:
                continue

            # New clients send a full 30-frame window; accept single-frame clients
            # too while they migrate to the batch contract.
            if isinstance(landmarks[0], list):
                sequence = landmarks[-30:]
            else:
                landmark_history.append(landmarks)
                landmark_history = landmark_history[-30:]
                sequence = landmark_history

            if len(sequence) >= 15:
                # Hand Activity Gate: require active hand landmarks in at least 50% of frames
                # to prevent hallucinating default-bias signs (e.g. 75% "key") on empty/idle frames.
                active_frames = sum(1 for frame in sequence if any(v != 0.0 for v in frame))
                if active_frames < (len(sequence) * 0.5):
                    continue

                label, confidence = sign_service.predict(sequence)
                seq_np = np.array(sequence, dtype=np.float32)
                energy = MotionAnalyzer.compute_motion_energy(seq_np)
                print(
                    f"[WS Sign] active={active_frames}/{len(sequence)} energy={energy:.2f} -> {label} ({confidence*100:.1f}%)"
                )

                # Broadcast prediction if confidence meets threshold (e.g. >= 60%)
                if confidence >= 0.60 and label not in ("unknown", "error", "idle"):
                    response = {
                        "type": "prediction",
                        "sign": label,
                        "confidence": confidence,
                        "timestamp": payload.get("timestamp"),
                    }
                    await websocket.send_text(json.dumps(response))

    except WebSocketDisconnect:
        print("Sign recognition WebSocket disconnected.")
    except Exception as e:
        print(f"Error in sign WebSocket session: {e}")
        try:
            await websocket.close()
        except Exception:
            pass
