export const JOINTS = [
  'shoulder_pan',
  'shoulder_lift',
  'elbow_flex',
  'wrist_flex',
  'wrist_roll',
  'gripper',
].map((key) => ({ key }))
export type Mode = 'rgb' | 'depth' | 'mask'
// Portrait, standard zoom. The SVG uses 6 black-bordered cells across an
// 8-cell viewBox on the 1170-pixel, 460 ppi display. Actual elevation can vary.
export const IPHONE_12_PRO = {
  marker_mm: ((1170 / 460) * 25.4 * (6 / 8)).toFixed(2),
  screen_mm: '7.4',
}
export type Workspace = {
  height: number
  forward: number
  right: number
  travel: number
  marker_mm: number
  screen_mm: number
  yaw: number
}
export type Point = { x: number; y: number }
export type SurveyKind = 'base' | 'block' | 'tray'
export type Projection = {
  eye: number[]
  rays: number[][]
  pivotX: number
  pivotZ: number
}
export function markerRight({
  right,
  travel,
}: Pick<Workspace, 'right' | 'travel'>) {
  return right - (travel ?? 0)
}
export function modeShortcut(
  e: Pick<
    KeyboardEvent,
    | 'key'
    | 'repeat'
    | 'ctrlKey'
    | 'altKey'
    | 'metaKey'
    | 'shiftKey'
    | 'isComposing'
  >,
  editing: boolean,
) {
  return (
    !editing &&
    !e.repeat &&
    !e.ctrlKey &&
    !e.altKey &&
    !e.metaKey &&
    !e.shiftKey &&
    !e.isComposing &&
    e.key.toLowerCase() === 'm'
  )
}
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
  method: 'paul' | 'hand'
  tracking: 'visible' | 'partial' | 'covered' | 'missing' | ''
  covered: number
  bridged: number
  workspace: Workspace
  projection: Projection | null
  floor: number
  flatFallback: boolean
  blockYaw: number
  alignment: string
  planeRms: number | null
  viewAngle: number | null
  reach: boolean[] | null
  changeable: boolean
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
  targetIssues: Record<string, string>
  manualTargets: boolean
  stableTargets: boolean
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
export function objectPixel(
  rect: Pick<DOMRect, 'left' | 'top' | 'width' | 'height'>,
  clientX: number,
  clientY: number,
  width: number,
  height: number,
) {
  // The live image is centered with object-fit: contain.
  const scale = Math.min(rect.width / width, rect.height / height)
  const x = (clientX - rect.left - rect.width / 2) / (width * scale) + 0.5
  const y = (clientY - rect.top - rect.height / 2) / (height * scale) + 0.5
  return x >= 0 && x < 1 && y >= 0 && y < 1 ? { x, y } : null
}
export function targetHint(s: Snapshot) {
  if (!s.registered) return 'Waiting for table alignment.'
  const auto = !s.manualTargets
  if (auto && s.changeable && !s.reach?.includes(false))
    return 'Auto looks for orange and cyan. Outline both items for other colors.'
  if (s.tracking === 'covered')
    return s.covered > 0
      ? 'Block covered · uncover within 2 s to check the estimated position.'
      : 'Block covered. Reveal the block to check its position.'
  if (s.tracking === 'partial' && s.labels.includes('Tray'))
    return s.phase === 'teaching'
      ? 'Partial match · tracking from the pixels with matching color and depth.'
      : 'Partial match · clear the gripper or redraw the part closely for setup.'
  if (s.stableTargets && s.reach?.includes(false)) {
    const which = ['Block', 'Tray'].filter((_, i) => !s.reach?.[i]).join(' & ')
    return auto
      ? 'Auto · ' + which + ' out of reach. Check Mask or outline both items.'
      : which + ' · vertical pose out of reach. Check base alignment.'
  }
  if (s.stableTargets)
    return auto
      ? 'Auto · check both items in Mask.'
      : 'Tracking your selection · orange part, blue tray in Mask.'
  if (s.labels.length === 2) return 'Checking both objects…'
  if (!s.manualTargets)
    return 'Select both items in RGB. Matching colors are OK.'
  for (const name of ['Block', 'Tray']) {
    const issue = s.targetIssues?.[name]
    if (issue && issue !== 'Click to select.') return name + ' · ' + issue
  }
  return s.labels.includes('Block')
    ? 'Now select the tray.'
    : 'Now select the block.'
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
