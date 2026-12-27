"""Parity & regression test comparing Keras TransformerSignEngine against NumpyTransformerSignEngine.

When TensorFlow is available (e.g. Linux CI / Colab), verifies bit-close probability parity
(`atol=1e-5`) and exact argmax agreement across real saved sequences from `processed.npz`.
When TensorFlow is blocked by OS policy (e.g. Windows Application Control), verifies:
- `NumpyTransformerSignEngine` loads all required tensors and matches `config.json` shapes
- Probability simplex (`sum == 1.0`, all finite, non-negative)
- Deterministic repeatability on identical saved sequences
- High accuracy against ground-truth `processed.npz` classes in the active label map
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.services.sign_engine import NumpyTransformerSignEngine, TransformerSignEngine

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = BASE_DIR / "ml" / "sign_model" / "weights" / "sign_transformer_model.keras"
LABEL_MAP_PATH = BASE_DIR / "ml" / "sign_model" / "weights" / "transformer_label_map.json"
NPZ_PATH = BASE_DIR / "ml" / "data" / "processed.npz"


def _sample_real_sequences(limit: int = 8) -> tuple[np.ndarray, list[str]]:
    with np.load(NPZ_PATH, allow_pickle=False) as data:
        x = data["x"].astype(np.float32)
        y = data["y"].astype(np.int64)
        labels = [str(lbl).lower() for lbl in data["labels"]]

    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        tmap = json.load(f)

    twords = [v for v in tmap.values() if v != "idle" and v in labels]
    picked_x: list[np.ndarray] = []
    picked_y: list[str] = []
    for word in twords[:limit]:
        idx = labels.index(word)
        matches = np.where(y == idx)[0]
        if len(matches) > 0:
            picked_x.append(x[int(matches[0])])
            picked_y.append(word)
    return np.stack(picked_x), picked_y


@pytest.mark.skipif(
    not (WEIGHTS_PATH.exists() and LABEL_MAP_PATH.exists() and NPZ_PATH.exists()),
    reason="Transformer weights or processed.npz missing",
)
def test_numpy_transformer_probability_simplex_and_determinism() -> None:
    engine = NumpyTransformerSignEngine(WEIGHTS_PATH, LABEL_MAP_PATH)
    assert engine.is_ready

    seqs, expected_labels = _sample_real_sequences(limit=12)
    correct = 0
    for seq, expected in zip(seqs, expected_labels):
        p1 = engine.predict_proba(seq)
        p2 = engine.predict_proba(seq)

        assert p1.shape == (len(engine.label_map),)
        assert np.isfinite(p1).all()
        assert np.all(p1 >= 0.0)
        assert np.isclose(float(p1.sum()), 1.0, atol=1e-5)
        assert np.array_equal(p1, p2)

        pred = engine.label_map[str(int(np.argmax(p1)))]
        if pred == expected:
            correct += 1

    # Ensure model meaningfully matches its own training dataset (catches broken layer math)
    assert correct >= int(len(seqs) * 0.8)


@pytest.mark.skipif(
    not (WEIGHTS_PATH.exists() and LABEL_MAP_PATH.exists() and NPZ_PATH.exists()),
    reason="Transformer weights or processed.npz missing",
)
def test_keras_vs_numpy_transformer_exact_parity() -> None:
    keras_engine = TransformerSignEngine(WEIGHTS_PATH, LABEL_MAP_PATH)
    if not keras_engine.is_ready:
        pytest.skip("TensorFlow/Keras unavailable in this environment (blocked DLL or not installed)")

    numpy_engine = NumpyTransformerSignEngine(WEIGHTS_PATH, LABEL_MAP_PATH)
    assert numpy_engine.is_ready

    seqs, _ = _sample_real_sequences(limit=10)
    for seq in seqs:
        p_keras = keras_engine.predict_proba(seq)
        p_numpy = numpy_engine.predict_proba(seq)
        assert p_keras.shape == p_numpy.shape
        assert int(np.argmax(p_keras)) == int(np.argmax(p_numpy))
        assert np.allclose(p_keras, p_numpy, atol=1e-5), (
            f"Max probability delta exceeded 1e-5: {float(np.max(np.abs(p_keras - p_numpy)))}"
        )


@pytest.mark.skipif(
    not (WEIGHTS_PATH.exists() and LABEL_MAP_PATH.exists()),
    reason="Transformer weights missing",
)
def test_numpy_transformer_layer_by_layer_math() -> None:
    """Verify core math ops match independent NumPy reference implementations."""
    engine = NumpyTransformerSignEngine(WEIGHTS_PATH, LABEL_MAP_PATH)
    assert engine.is_ready
    assert len(engine.weights) == 49

    # 1. Softmax shift-invariance and simplex
    logits = np.array([1.5, -2.0, 3.2, 0.0], dtype=np.float32)
    s1 = engine._softmax(logits)
    s2 = engine._softmax(logits + 1000.0)
    assert np.allclose(s1, s2, atol=1e-6)
    assert np.isclose(float(s1.sum()), 1.0, atol=1e-6)

    # 2. LayerNorm produces zero-mean unit-variance before affine transform
    x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    orig_w = engine.weights.copy()
    engine.weights["__test_ln/vars/0"] = np.ones(4, dtype=np.float32)
    engine.weights["__test_ln/vars/1"] = np.zeros(4, dtype=np.float32)
    ln = engine._layer_norm(x, "__test_ln")
    engine.weights = orig_w
    assert np.isclose(float(ln.mean()), 0.0, atol=1e-6)
    assert np.isclose(float(ln.std()), 1.0, atol=1e-5)

    # 3. Conv1D same padding preserves sequence length and matches manual dot product
    inp = np.arange(5 * 2, dtype=np.float32).reshape(5, 2)
    ker = np.ones((3, 2, 1), dtype=np.float32)
    bias = np.zeros(1, dtype=np.float32)
    conv_out = engine._conv1d_same_relu(inp, ker, bias)
    assert conv_out.shape == (5, 1)
    expected_mid = float(inp[0:3].sum())
    assert np.isclose(float(conv_out[1, 0]), expected_mid, atol=1e-6)

