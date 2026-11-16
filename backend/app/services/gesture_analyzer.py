"""Gesture analysis utilities for motion energy estimation and static hand pose recognition."""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np


class MotionAnalyzer:
    """Calculates motion energy and velocity across sequential landmark frames."""

    @staticmethod
    def compute_motion_energy(sequence: np.ndarray) -> float:
        """Computes average frame-to-frame landmark displacement (velocity).

        Parameters
        ----------
        sequence : np.ndarray
            Shape (T, 126) where T is frame count.

        Returns
        -------
        float
            Mean Euclidean displacement between adjacent frames.
        """
        if sequence.shape[0] < 2:
            return 0.0

        # Calculate frame-to-frame deltas: shape (T-1, 126)
        deltas = np.diff(sequence, axis=0)
        # Compute magnitude per transition
        step_norms = np.linalg.norm(deltas, axis=1)
        return float(np.mean(step_norms))

    @staticmethod
    def active_frame_ratio(sequence: np.ndarray) -> float:
        """Returns the ratio of non-zero landmark frames in the sequence."""
        if sequence.shape[0] == 0:
            return 0.0
        active = sum(1 for frame in sequence if np.any(frame != 0.0))
        return float(active / sequence.shape[0])


class StaticPoseClassifier:
    """Fast geometric classifier for single-frame 3D hand landmarks.

    MediaPipe Hand Landmarks layout:
      0: Wrist
      1-4: Thumb (CMC, MCP, IP, Tip)
      5-8: Index (MCP, PIP, DIP, Tip)
      9-12: Middle (MCP, PIP, DIP, Tip)
      13-16: Ring (MCP, PIP, DIP, Tip)
      17-20: Pinky (MCP, PIP, DIP, Tip)
    """

    @classmethod
    def classify_hand(cls, hand_points: np.ndarray) -> Optional[Tuple[str, float]]:
        """Classify a 21x3 normalized hand landmark array into a static pose.

        Returns (pose_name, confidence) or None if no specific static pose is matched.
        """
        if hand_points.shape != (21, 3):
            return None

        # Check if hand is mostly empty/zero
        if np.linalg.norm(hand_points) < 0.1:
            return None

        # Wrist is at [0]
        # In TruVision normalized format, wrist is at (0, 0, 0) and coords are scaled by max radius.
        wrist = hand_points[0]

        # Finger tips
        tip_indices = [4, 8, 12, 16, 20]
        # Finger PIPs (or MCP for thumb)
        pip_indices = [2, 6, 10, 14, 18]

        # Distances from wrist to tips
        d_tips = np.linalg.norm(hand_points[tip_indices] - wrist, axis=1)
        # Distances from wrist to joints
        d_pips = np.linalg.norm(hand_points[pip_indices] - wrist, axis=1)

        # Check finger extensions
        # Index, Middle, Ring, Pinky extended if tip distance is significantly greater than PIP
        index_ext = d_tips[1] > (d_pips[1] + 0.10) and d_tips[1] > 0.65
        middle_ext = d_tips[2] > (d_pips[2] + 0.10) and d_tips[2] > 0.65
        ring_ext = d_tips[3] > (d_pips[3] + 0.10) and d_tips[3] > 0.60
        pinky_ext = d_tips[4] > (d_pips[4] + 0.10) and d_tips[4] > 0.55

        # Thumb extension: tip distance from index MCP (5)
        d_thumb_index = float(np.linalg.norm(hand_points[4] - hand_points[5]))
        thumb_ext = d_tips[0] > 0.60 and d_thumb_index > 0.35

        # 1. Open Hand / Palm / Stop / Hand Raised
        # All 4 fingers clearly extended, thumb relaxed or extended
        if index_ext and middle_ext and ring_ext and pinky_ext:
            conf = 0.95 if thumb_ext else 0.90
            return "open hand", conf

        # 2. Fist
        # All 4 fingers curled inward (tip distance <= PIP distance or < 0.50)
        index_curled = d_tips[1] < (d_pips[1] + 0.05) or d_tips[1] < 0.50
        middle_curled = d_tips[2] < (d_pips[2] + 0.05) or d_tips[2] < 0.50
        ring_curled = d_tips[3] < (d_pips[3] + 0.05) or d_tips[3] < 0.50
        pinky_curled = d_tips[4] < (d_pips[4] + 0.05) or d_tips[4] < 0.50

        if index_curled and middle_curled and ring_curled and pinky_curled:
            # Check thumb for Thumbs Up vs pure Fist
            # In image/webcam space, -Y is UP (top of screen).
            # If thumb tip Y is well above wrist (-y) while fingers are curled:
            thumb_y_rel = hand_points[4, 1] - wrist[1]
            if thumb_ext and thumb_y_rel < -0.30:
                return "thumbs up", 0.92
            return "fist", 0.88

        # 3. Peace / Victory (V sign)
        # Index and middle extended; ring and pinky curled
        if index_ext and middle_ext and ring_curled and pinky_curled:
            return "peace", 0.92

        # 4. Pointing
        # Only index extended; middle, ring, pinky curled
        if index_ext and middle_curled and ring_curled and pinky_curled:
            return "pointing", 0.90

        return None

    @classmethod
    def classify_frame(cls, frame_126: np.ndarray) -> Optional[Tuple[str, float]]:
        """Classifies a 126-dim feature frame (left hand 0..62, right hand 63..125)."""
        if frame_126.shape[0] != 126:
            return None

        lh = frame_126[:63].reshape(21, 3)
        rh = frame_126[63:].reshape(21, 3)

        # Prefer the dominant / active hand
        rh_norm = float(np.linalg.norm(rh))
        lh_norm = float(np.linalg.norm(lh))

        if rh_norm > 0.2:
            rh_res = cls.classify_hand(rh)
            if rh_res:
                return rh_res

        if lh_norm > 0.2:
            lh_res = cls.classify_hand(lh)
            if lh_res:
                return lh_res

        return None
