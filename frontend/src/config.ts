export const JOINTS = [
  'shoulder_pan',
  'shoulder_lift',
  'elbow_flex',
  'wrist_flex',
  'wrist_roll',
  'gripper',
].map((key) => ({ key }))
export type Mode = 'rgb' | 'depth' | 'mask'
export type Preview = {
  points?: number[][] | null
  start: number[]
  frames: {
    pose: number[]
    xyz: number[]
    reachable: boolean
    mm: number
    degrees: number
  }[]
}
export type Snapshot = {
  points: number[][] | null
  phase: string
  revision: number
  message: string
  notice: string
  mode: 'simulation' | 'hardware'
  sound: boolean
  remaining: number
  elapsed: number
  samples: number
  pose: number[]
  goal: number[] | null
  block: number[]
  tray: number[]
  prediction: Preview | null
  liveQuery: boolean
  voice: string
  level: number
  transcript: string
  gemini: boolean
  camera: boolean
  registered: boolean
  labels: string[]
  cameraError: string
  wearable: boolean
  arm: boolean
  armStatus: string
  ports: string[]
  policy: boolean
  policyStatus: string
  calibration: string
  mounted: boolean
}
export const START = [30, -25, 17, 60, 0, 72]
export function samplePreview(prediction: Preview, fraction: number) {
  const index = Math.min(1, Math.max(0, fraction)) * prediction.frames.length
  const i = Math.min(prediction.frames.length - 1, Math.floor(index))
  const a = i === 0 ? prediction.start : prediction.frames[i - 1].pose
  return prediction.frames[i].pose.map(
    (v, j) => a[j] + (v - a[j]) * (index - i),
  )
}
