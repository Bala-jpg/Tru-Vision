import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.services.sign_service import SignService

router = APIRouter()
sign_service = SignService()


@router.websocket("/ws/sign")
async def websocket_sign_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time sign language classification (TruVision v2 Stage A).

    Supports:
    - Configurable modes: `transformer_only` (default), `static_only`, `debug`, `hybrid`.
    - Manual isolated sign capture (`isolated_capture: true`) with training-compatible resampling.
    - Explicit unknown-gesture rejection (`accepted`, `state`, `rejection_reason`).
    - Full telemetry (`type: "debug"`) when `debug=true`, `mode="debug"`, or `isolated_capture=true`.
    """
    await websocket.accept()
    print("Sign recognition WebSocket connection established.")

    landmark_history: list = []

    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)

            landmarks = payload.get("landmarks")
            if not landmarks:
                continue

            isolated_capture = bool(payload.get("isolated_capture", False))
            if isinstance(landmarks[0], list):
                sequence = landmarks if isolated_capture else landmarks[-30:]
            else:
                landmark_history.append(landmarks)
                landmark_history = landmark_history[-30:]
                sequence = landmark_history

            min_frames = 5 if isolated_capture else 15
            if len(sequence) >= min_frames:
                active_frames = sum(1 for frame in sequence if any(v != 0.0 for v in frame))
                if active_frames < (len(sequence) * 0.3 if isolated_capture else len(sequence) * 0.5):
                    continue

                mode = payload.get("mode")
                transformer_only = (
                    True if payload.get("transformer_only") is True else None
                )
                debug_mode = bool(payload.get("debug", False)) or mode == "debug" or isolated_capture

                detail = sign_service.predict_detailed(
                    sequence,
                    mode=mode if isinstance(mode, str) else None,
                    transformer_only=transformer_only,
                    isolated_capture=isolated_capture,
                    min_confidence=payload.get("min_confidence"),
                    min_margin=payload.get("min_margin"),
                )
                print(
                    f"[WS Sign] mode={detail['mode']} state={detail['state']} "
                    f"active={active_frames}/{len(sequence)} energy={detail['motion_energy']:.2f} "
                    f"src={detail['source']} -> {detail['label']} ({detail['confidence']*100:.1f}%) "
                    f"margin={detail['margin']*100:.1f}% [{detail['inference_ms']:.1f}ms]"
                    + (f" reject={detail['rejection_reason']}" if detail["rejection_reason"] else "")
                )

                if debug_mode:
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "debug",
                                "active_frames": active_frames,
                                "sequence_length": len(sequence),
                                "timestamp": payload.get("timestamp"),
                                **detail,
                            }
                        )
                    )

                # Only emit accepted RECOGNIZED predictions (never forward UNKNOWN/IDLE to TTS/Gemini)
                if detail["accepted"] and detail["state"] == "RECOGNIZED":
                    response = {
                        "type": "prediction",
                        "sign": detail["label"],
                        "confidence": detail["confidence"],
                        "margin": detail["margin"],
                        "state": detail["state"],
                        "source": detail["source"],
                        "mode": detail["mode"],
                        "top3": detail["top3"],
                        "top5": detail["top5"],
                        "inference_ms": detail["inference_ms"],
                        "isolated_capture": isolated_capture,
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
