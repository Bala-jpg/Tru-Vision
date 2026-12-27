"""Versioned feature schema specifications for TruVision 1.0 -> 2.0.

All feature dimensions are computed dynamically from the enabled block sizes —
features are never padded or truncated to force a hardcoded dimension.
"""

from __future__ import annotations

from dataclasses import dataclass

# Selected upper-body MediaPipe Pose indices (8 landmarks x 2 (x, y) = 16 dims)
POSE_LANDMARK_INDICES: tuple[int, ...] = (
    0,   # nose
    11,  # left shoulder
    12,  # right shoulder
    13,  # left elbow
    14,  # right elbow
    15,  # left wrist
    16,  # right wrist
)

# Selected facial reference MediaPipe FaceMesh indices (6 landmarks x 2 (x, y) = 12 dims)
FACE_LANDMARK_INDICES: tuple[int, ...] = (
    1,    # nose tip
    13,   # upper lip center
    14,   # lower lip center
    61,   # left mouth corner
    291,  # right mouth corner
    152,  # chin
)


@dataclass(frozen=True)
class FeatureSchema:
    name: str
    local_hand_dim: int = 126           # 2 hands * 21 landmarks * 3 (x, y, z)
    include_body_wrists: bool = False   # 2 hands * 2 (x, y) = 4
    include_pose: bool = False          # 7 pose + 1 shoulder midpoint * 2 (x, y) = 16
    include_face: bool = False          # 6 facial refs * 2 (x, y) = 12
    include_presence_masks: bool = False  # [left_present, right_present] = 2

    @property
    def total_dim(self) -> int:
        dim = self.local_hand_dim
        if self.include_body_wrists:
            dim += 4
        if self.include_pose:
            dim += (len(POSE_LANDMARK_INDICES) + 1) * 2
        if self.include_face:
            dim += len(FACE_LANDMARK_INDICES) * 2
        if self.include_presence_masks:
            dim += 2
        return dim


FEATURE_SCHEMAS: dict[str, FeatureSchema] = {
    "v1_hand_only_126": FeatureSchema(
        name="v1_hand_only_126",
        local_hand_dim=126,
    ),
    "v2_hand_wrist_130": FeatureSchema(
        name="v2_hand_wrist_130",
        local_hand_dim=126,
        include_body_wrists=True,
    ),
    "v2_hand_wrist_pose_146": FeatureSchema(
        name="v2_hand_wrist_pose_146",
        local_hand_dim=126,
        include_body_wrists=True,
        include_pose=True,
    ),
    "v2_full_160": FeatureSchema(
        name="v2_full_160",
        local_hand_dim=126,
        include_body_wrists=True,
        include_pose=True,
        include_face=True,
        include_presence_masks=True,
    ),
}


def get_schema(name: str = "v1_hand_only_126") -> FeatureSchema:
    if name not in FEATURE_SCHEMAS:
        raise KeyError(f"Unknown feature schema '{name}'. Available: {list(FEATURE_SCHEMAS)}")
    return FEATURE_SCHEMAS[name]
