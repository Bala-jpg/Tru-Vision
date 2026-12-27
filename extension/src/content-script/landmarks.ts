import type { NormalizedLandmark } from '@mediapipe/tasks-vision'

export const LANDMARK_FEATURES_PER_FRAME = 126

/** Build the model input: 21 wrist-relative xyz points for each hand. */
export function normalizeHandLandmarks(
  hands: Array<{ side: 'Left' | 'Right'; points: NormalizedLandmark[] }>
): number[] {
  const features = new Array<number>(LANDMARK_FEATURES_PER_FRAME).fill(0)

  for (const { side, points } of hands) {
    if (points.length !== 21) continue

    const wrist = points[0]
    const scale = Math.max(
      ...points.map((point) =>
        Math.hypot(point.x - wrist.x, point.y - wrist.y, (point.z ?? 0) - (wrist.z ?? 0))
      ),
      1e-6
    )
    // MediaPipe HandLandmarker assumes a mirrored selfie image when labeling
    // handedness; raw getUserMedia/Meet video buffers are un-mirrored, so
    // 'Left' corresponds to the signer's right hand (slot 63..125) and vice versa.
    const offset = side === 'Left' ? 63 : 0

    points.forEach((point, index) => {
      features[offset + index * 3] = (point.x - wrist.x) / scale
      features[offset + index * 3 + 1] = (point.y - wrist.y) / scale
      features[offset + index * 3 + 2] = ((point.z ?? 0) - (wrist.z ?? 0)) / scale
    })
  }

  return features
}
