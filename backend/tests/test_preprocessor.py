import numpy as np

from ml.data.preprocessor import (
    FEATURE_COUNT,
    FRAME_COUNT,
    normalize_frame,
    normalize_hand,
    pad_or_sample,
)


def test_hand_normalization_is_wrist_relative_and_scale_invariant() -> None:
    points = np.zeros((21, 3), dtype=np.float32)
    points[1] = [2.0, 0.0, 0.0]
    normalized = normalize_hand(points)

    assert np.allclose(normalized[0], [0.0, 0.0, 0.0])
    assert np.allclose(normalized[1], [1.0, 0.0, 0.0])


def test_frame_shape_and_sequence_window_are_fixed() -> None:
    frame = normalize_frame(np.zeros((42, 3), dtype=np.float32))
    sequence = pad_or_sample(np.stack([frame, frame]))

    assert frame.shape == (FEATURE_COUNT,)
    assert sequence.shape == (FRAME_COUNT, FEATURE_COUNT)
    assert np.count_nonzero(sequence) == 0
