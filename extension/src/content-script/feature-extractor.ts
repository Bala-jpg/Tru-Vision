/**
 * Shared TypeScript feature extractor mirroring `backend/ml/v2_features/extractor.py`.
 *
 * Keeps v1 `(30, 126)` compatibility intact while preparing versioned v2 body- and
 * face-aware schemas (`v2_hand_wrist_130`, `v2_hand_wrist_pose_146`, `v2_full_160`).
 */

import type { NormalizedLandmark } from '@mediapipe/tasks-vision'

export type FeatureSchemaName =
  | 'v1_hand_only_126'
  | 'v2_hand_wrist_130'
  | 'v2_hand_wrist_pose_146'
  | 'v2_full_160'

export const POSE_LANDMARK_INDICES = [0, 11, 12, 13, 14, 15, 16] as const
export const FACE_LANDMARK_INDICES = [1, 13, 14, 61, 291, 152] as const

export interface FeatureSchemaSpec {
  name: FeatureSchemaName
  includeBodyWrists: boolean
  includePose: boolean
  includeFace: boolean
  includePresenceMasks: boolean
  totalDim: number
}

export const FEATURE_SCHEMAS: Record<FeatureSchemaName, FeatureSchemaSpec> = {
  v1_hand_only_126: {
    name: 'v1_hand_only_126',
    includeBodyWrists: false,
    includePose: false,
    includeFace: false,
    includePresenceMasks: false,
    totalDim: 126,
  },
  v2_hand_wrist_130: {
    name: 'v2_hand_wrist_130',
    includeBodyWrists: true,
    includePose: false,
    includeFace: false,
    includePresenceMasks: false,
    totalDim: 130,
  },
  v2_hand_wrist_pose_146: {
    name: 'v2_hand_wrist_pose_146',
    includeBodyWrists: true,
    includePose: true,
    includeFace: false,
    includePresenceMasks: false,
    totalDim: 146,
  },
  v2_full_160: {
    name: 'v2_full_160',
    includeBodyWrists: true,
    includePose: true,
    includeFace: true,
    includePresenceMasks: true,
    totalDim: 160,
  },
}

function normalizeLocalHand(points: NormalizedLandmark[] | null): {
  features: number[]
  present: boolean
} {
  if (!points || points.length !== 21) {
    return { features: new Array<number>(63).fill(0), present: false }
  }
  const wrist = points[0]
  const scale = Math.max(
    ...points.map((p) =>
      Math.hypot(p.x - wrist.x, p.y - wrist.y, (p.z ?? 0) - (wrist.z ?? 0))
    ),
    1e-6
  )
  const out = new Array<number>(63)
  points.forEach((p, idx) => {
    out[idx * 3] = (p.x - wrist.x) / scale
    out[idx * 3 + 1] = (p.y - wrist.y) / scale
    out[idx * 3 + 2] = ((p.z ?? 0) - (wrist.z ?? 0)) / scale
  })
  return { features: out, present: true }
}

function computeBodyFrame(
  pose: NormalizedLandmark[] | null,
  aspectRatio: number
): { cx: number; cy: number; scale: number; valid: boolean } {
  if (!pose || pose.length <= 12) {
    return { cx: 0, cy: 0, scale: 1, valid: false }
  }
  const lx = pose[11].x * aspectRatio
  const ly = pose[11].y
  const rx = pose[12].x * aspectRatio
  const ry = pose[12].y
  const dist = Math.hypot(lx - rx, ly - ry)
  if (!Number.isFinite(dist) || dist < 1e-3) {
    return { cx: 0, cy: 0, scale: 1, valid: false }
  }
  return { cx: (lx + rx) * 0.5, cy: (ly + ry) * 0.5, scale: dist, valid: true }
}

export function extractFrameFeatures(options: {
  leftHand: NormalizedLandmark[] | null
  rightHand: NormalizedLandmark[] | null
  poseLandmarks?: NormalizedLandmark[] | null
  faceLandmarks?: NormalizedLandmark[] | null
  schemaName?: FeatureSchemaName
  aspectRatio?: number
}): number[] {
  const {
    leftHand,
    rightHand,
    poseLandmarks = null,
    faceLandmarks = null,
    schemaName = 'v2_full_160',
    aspectRatio = 4 / 3,
  } = options
  const spec = FEATURE_SCHEMAS[schemaName]
  const lh = normalizeLocalHand(leftHand)
  const rh = normalizeLocalHand(rightHand)
  const output: number[] = [...lh.features, ...rh.features]

  const body = computeBodyFrame(poseLandmarks, aspectRatio)

  if (spec.includeBodyWrists) {
    const wrists = [0, 0, 0, 0]
    if (body.valid) {
      if (lh.present && leftHand) {
        wrists[0] = (leftHand[0].x * aspectRatio - body.cx) / body.scale
        wrists[1] = (leftHand[0].y - body.cy) / body.scale
      }
      if (rh.present && rightHand) {
        wrists[2] = (rightHand[0].x * aspectRatio - body.cx) / body.scale
        wrists[3] = (rightHand[0].y - body.cy) / body.scale
      }
    }
    output.push(...wrists)
  }

  if (spec.includePose) {
    const poseVec = new Array<number>((POSE_LANDMARK_INDICES.length + 1) * 2).fill(0)
    if (body.valid && poseLandmarks) {
      POSE_LANDMARK_INDICES.forEach((idx, i) => {
        const pt = poseLandmarks[idx]
        if (pt && Number.isFinite(pt.x) && Number.isFinite(pt.y)) {
          poseVec[i * 2] = (pt.x * aspectRatio - body.cx) / body.scale
          poseVec[i * 2 + 1] = (pt.y - body.cy) / body.scale
        }
      })
    }
    output.push(...poseVec)
  }

  if (spec.includeFace) {
    const faceVec = new Array<number>(FACE_LANDMARK_INDICES.length * 2).fill(0)
    if (body.valid && faceLandmarks) {
      FACE_LANDMARK_INDICES.forEach((idx, i) => {
        const pt = faceLandmarks[idx]
        if (pt && Number.isFinite(pt.x) && Number.isFinite(pt.y)) {
          faceVec[i * 2] = (pt.x * aspectRatio - body.cx) / body.scale
          faceVec[i * 2 + 1] = (pt.y - body.cy) / body.scale
        }
      })
    }
    output.push(...faceVec)
  }

  if (spec.includePresenceMasks) {
    output.push(lh.present ? 1 : 0, rh.present ? 1 : 0)
  }

  return output
}
