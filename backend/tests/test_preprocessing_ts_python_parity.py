"""Regression tests verifying:
1. Trailing-zero alignment in `resample_to_window()` (matches `processed.npz`).
2. Exact numerical parity between Python `preprocessor.normalize_frame()` and
   TypeScript `extension/src/content-script/landmarks.ts:normalizeHandLandmarks()`.
3. TypeScript `PredictionStabilizer` majority-vote & reset behavior.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from app.services.sign_service import resample_to_window
from ml.data.preprocessor import normalize_frame

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
LANDMARKS_TS = REPO_ROOT / "extension" / "src" / "content-script" / "landmarks.ts"
STABILIZER_TS = REPO_ROOT / "extension" / "src" / "content-script" / "prediction-stabilizer.ts"


def test_resample_to_window_trims_leading_zeros_and_pads_trailing() -> None:
    leading_zeros = [[0.0] * 126 for _ in range(8)]
    active = [[float(i + 1)] * 126 for i in range(10)]
    seq = leading_zeros + active  # 18 frames with 8 leading zeros

    out = resample_to_window(seq, target_len=30)
    assert out.shape == (30, 126)
    # First active frame moved to index 0
    assert out[0, 0] == 1.0
    assert out[9, 0] == 10.0
    # Zero padding is strictly trailing
    assert np.all(out[10:] == 0.0)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_python_and_typescript_normalization_exact_parity() -> None:
    rng = np.random.default_rng(7)
    raw_left = rng.uniform(0.1, 0.9, size=(21, 3)).astype(np.float32)
    raw_right = rng.uniform(0.1, 0.9, size=(21, 3)).astype(np.float32)

    # In Python preprocessor.py: slot 0..62 = left_hand, slot 63..125 = right_hand.
    # In TS landmarks.ts: raw 'Right' maps to slot 0..62 (LH) and raw 'Left' maps to slot 63..125 (RH).
    py_frame = normalize_frame(np.concatenate([raw_left, raw_right], axis=0))

    payload = {
        "hands": [
            {
                "side": "Right",
                "points": [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2])} for p in raw_left],
            },
            {
                "side": "Left",
                "points": [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2])} for p in raw_right],
            },
        ]
    }
    ts_url = LANDMARKS_TS.as_uri()
    js = (
        f"import {{ normalizeHandLandmarks }} from '{ts_url}';"
        f"const out = normalizeHandLandmarks({json.dumps(payload['hands'])});"
        "console.log(JSON.stringify(out));"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js],
        capture_output=True,
        text=True,
        check=True,
    )
    ts_frame = np.asarray(json.loads(proc.stdout.strip()), dtype=np.float32)
    assert ts_frame.shape == (126,)
    assert np.allclose(py_frame, ts_frame, atol=1e-6)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_typescript_prediction_stabilizer_majority_vote() -> None:
    stab_url = STABILIZER_TS.as_uri()
    js = (
        f"import {{ PredictionStabilizer }} from '{stab_url}';"
        "const s = new PredictionStabilizer({ windowSize: 3, minVotes: 2 });"
        "const r = ["
        "  s.push('hello'),"
        "  s.push('thankyou'),"
        "  s.push('hello'),"
        "  s.push('family', true),"
        "  s.push('hello'),"
        "];"
        "console.log(JSON.stringify(r));"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js],
        capture_output=True,
        text=True,
        check=True,
    )
    results = json.loads(proc.stdout.strip())
    assert results == [None, None, "hello", "family", None]
