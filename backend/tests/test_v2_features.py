"""Regression tests for TruVision 2.0 versioned feature schemas and extractor."""

import numpy as np

from ml.v2_features import FEATURE_SCHEMAS, extract_frame_features


def _make_pose(left_sh=(0.6, 0.5, 0.0), right_sh=(0.4, 0.5, 0.0)) -> np.ndarray:
    pose = np.zeros((33, 3), dtype=np.float32)
    pose[0] = [0.5, 0.3, 0.0]   # nose
    pose[11] = left_sh
    pose[12] = right_sh
    pose[13] = [0.65, 0.7, 0.0]
    pose[14] = [0.35, 0.7, 0.0]
    pose[15] = [0.65, 0.9, 0.0]
    pose[16] = [0.35, 0.9, 0.0]
    return pose


def _make_hand(wrist=(0.5, 0.5, 0.0)) -> np.ndarray:
    h = np.zeros((21, 3), dtype=np.float32)
    h[0] = wrist
    for i in range(1, 21):
        h[i] = [wrist[0] + 0.01 * i, wrist[1] - 0.02 * i, 0.0]
    return h


def _make_face() -> np.ndarray:
    face = np.zeros((468, 3), dtype=np.float32)
    face[1] = [0.5, 0.30, 0.0]
    face[13] = [0.5, 0.34, 0.0]
    face[14] = [0.5, 0.36, 0.0]
    face[61] = [0.47, 0.35, 0.0]
    face[291] = [0.53, 0.35, 0.0]
    face[152] = [0.5, 0.42, 0.0]
    return face


def test_all_schema_dimensions_match_spec() -> None:
    expected = {
        "v1_hand_only_126": 126,
        "v2_hand_wrist_130": 130,
        "v2_hand_wrist_pose_146": 146,
        "v2_full_160": 160,
    }
    lh, rh, pose, face = _make_hand((0.6, 0.4, 0.0)), _make_hand((0.4, 0.4, 0.0)), _make_pose(), _make_face()
    for name, dim in expected.items():
        assert FEATURE_SCHEMAS[name].total_dim == dim
        vec = extract_frame_features(lh, rh, pose, face, schema_name=name)
        assert vec.shape == (dim,)
        assert np.isfinite(vec).all()


def test_global_wrist_trajectory_separates_identical_hand_shapes() -> None:
    pose = _make_pose()
    face = _make_face()
    # Identical finger shape placed near forehead vs chest
    high_rh = _make_hand((0.5, 0.20, 0.0))
    low_rh = _make_hand((0.5, 0.65, 0.0))

    v1_high = extract_frame_features(None, high_rh, pose, face, schema_name="v1_hand_only_126")
    v1_low = extract_frame_features(None, low_rh, pose, face, schema_name="v1_hand_only_126")
    # In v1, identical hand shapes become indistinguishable
    assert np.allclose(v1_high, v1_low)

    v2_high = extract_frame_features(None, high_rh, pose, face, schema_name="v2_full_160")
    v2_low = extract_frame_features(None, low_rh, pose, face, schema_name="v2_full_160")
    # In v2, body-relative wrist Y preserves global location!
    assert abs(float(v2_high[129] - v2_low[129])) > 1.0
    # Hand presence masks: left=0, right=1
    assert list(v2_high[-2:]) == [0.0, 1.0]


def test_missing_or_collapsed_shoulders_are_safe() -> None:
    rh = _make_hand((0.4, 0.4, 0.0))
    bad_pose = _make_pose(left_sh=(0.5, 0.5, 0.0), right_sh=(0.5, 0.5, 0.0))
    vec = extract_frame_features(None, rh, bad_pose, _make_face(), schema_name="v2_full_160")
    assert vec.shape == (160,)
    assert np.isfinite(vec).all()
    assert np.all(vec[126:158] == 0.0)
    assert list(vec[-2:]) == [0.0, 1.0]
