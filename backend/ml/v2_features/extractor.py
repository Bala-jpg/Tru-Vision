"""Shared Python feature extractor matching `extension/src/content-script/feature-extractor.ts`.

Preserves:
- Local wrist-centered hand landmarks (H_local = (H - H_wrist) / HandScale)
- Body-relative wrist trajectories ((wrist - shoulder_center) / shoulder_distance)
- Selected upper-body pose landmarks (aspect-ratio corrected 2D)
- Selected facial reference landmarks (upper/lower lip, mouth corners, nose, chin)
- Explicit left/right hand presence masks

Missing shoulders or near-zero denominators fall back safely to zeros without NaNs/Infs.
Incompatible hand/pose/face Z-depths are deliberately NOT mixed in body-relative coordinates.
"""

from __future__ import annotations

import numpy as np

from ml.v2_features.schema import (
    FACE_LANDMARK_INDICES,
    POSE_LANDMARK_INDICES,
    FeatureSchema,
    get_schema,
)


def _safe_xy(point: np.ndarray, aspect_ratio: float) -> np.ndarray:
    return np.array([float(point[0]) * aspect_ratio, float(point[1])], dtype=np.float32)


def _compute_body_frame(
    pose_landmarks: np.ndarray | None,
    aspect_ratio: float,
    min_shoulder_dist: float = 1e-3,
) -> tuple[np.ndarray, float, bool]:
    """Compute (shoulder_center_xy, shoulder_distance, valid) safely."""
    if pose_landmarks is None or pose_landmarks.shape[0] <= 12:
        return np.zeros(2, dtype=np.float32), 1.0, False
    ls = _safe_xy(pose_landmarks[11], aspect_ratio)
    rs = _safe_xy(pose_landmarks[12], aspect_ratio)
    if not (np.isfinite(ls).all() and np.isfinite(rs).all()):
        return np.zeros(2, dtype=np.float32), 1.0, False
    dist = float(np.linalg.norm(ls - rs))
    if dist < min_shoulder_dist:
        return np.zeros(2, dtype=np.float32), 1.0, False
    center = (ls + rs) * 0.5
    return center.astype(np.float32), dist, True


def normalize_hand_local(points: np.ndarray | None) -> tuple[np.ndarray, bool]:
    """Normalize a 21x3 hand around its wrist and by its max wrist radius."""
    if points is None or points.shape != (21, 3) or not np.isfinite(points).all():
        return np.zeros((21, 3), dtype=np.float32), False
    if not np.any(points != 0.0):
        return np.zeros((21, 3), dtype=np.float32), False
    relative = points.astype(np.float32) - points[0].astype(np.float32)
    scale = max(float(np.linalg.norm(relative, axis=1).max()), 1e-6)
    return (relative / scale).astype(np.float32), True


def extract_frame_features(
    left_hand: np.ndarray | None = None,
    right_hand: np.ndarray | None = None,
    pose_landmarks: np.ndarray | None = None,
    face_landmarks: np.ndarray | None = None,
    schema_name: str = "v2_full_160",
    aspect_ratio: float = 4.0 / 3.0,
) -> np.ndarray:
    """Extract a 1D feature vector for one frame under the requested schema."""
    schema: FeatureSchema = get_schema(schema_name)
    parts: list[np.ndarray] = []

    lh_local, lh_present = normalize_hand_local(left_hand)
    rh_local, rh_present = normalize_hand_local(right_hand)
    parts.append(np.concatenate([lh_local, rh_local], axis=0).reshape(-1))

    center, scale, body_valid = _compute_body_frame(pose_landmarks, aspect_ratio)

    if schema.include_body_wrists:
        wrists = np.zeros(4, dtype=np.float32)
        if body_valid:
            if lh_present and left_hand is not None:
                wrists[0:2] = (_safe_xy(left_hand[0], aspect_ratio) - center) / scale
            if rh_present and right_hand is not None:
                wrists[2:4] = (_safe_xy(right_hand[0], aspect_ratio) - center) / scale
        parts.append(wrists)

    if schema.include_pose:
        pose_vec = np.zeros((len(POSE_LANDMARK_INDICES) + 1) * 2, dtype=np.float32)
        if body_valid and pose_landmarks is not None:
            out_i = 0
            for idx in POSE_LANDMARK_INDICES:
                if idx < pose_landmarks.shape[0] and np.isfinite(pose_landmarks[idx][:2]).all():
                    pose_vec[out_i : out_i + 2] = (_safe_xy(pose_landmarks[idx], aspect_ratio) - center) / scale
                out_i += 2
            # Shoulder midpoint in body-relative coords is always (0, 0)
            pose_vec[out_i : out_i + 2] = 0.0
        parts.append(pose_vec)

    if schema.include_face:
        face_vec = np.zeros(len(FACE_LANDMARK_INDICES) * 2, dtype=np.float32)
        if body_valid and face_landmarks is not None:
            out_i = 0
            for idx in FACE_LANDMARK_INDICES:
                if idx < face_landmarks.shape[0] and np.isfinite(face_landmarks[idx][:2]).all():
                    face_vec[out_i : out_i + 2] = (_safe_xy(face_landmarks[idx], aspect_ratio) - center) / scale
                out_i += 2
        parts.append(face_vec)

    if schema.include_presence_masks:
        parts.append(np.array([1.0 if lh_present else 0.0, 1.0 if rh_present else 0.0], dtype=np.float32))

    result = np.concatenate(parts, axis=0).astype(np.float32)
    assert result.shape == (schema.total_dim,), f"Expected {schema.total_dim}, got {result.shape}"
    return result
