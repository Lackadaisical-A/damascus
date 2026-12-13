import { Quaternion } from 'three'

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
export type MarkerSource = 'paper' | 'phone'
export type Workspace = {
  source?: MarkerSource
  height: number
  forward: number
  right: number
  travel: number
  marker_mm: number
  screen_mm: number
  yaw: number
}
export function markerSource(ws: Workspace): MarkerSource {
  return ws.screen_mm > 0 ? 'phone' : 'paper'
}
export function markerWorkspace(
  {
    workspace,
    alternateWorkspace,
  }: Pick<Snapshot, 'workspace' | 'alternateWorkspace'>,
  source: MarkerSource,
): Workspace {
  const saved = [workspace, alternateWorkspace].find(
    (ws) => ws && markerSource(ws) === source,
  )
  // Both media share the same mount and slider. Each can sit at a
  // different location and angle on the table.
  if (saved)
    return {
      ...saved,
      source,
      height: workspace.height,
      travel: workspace.travel,
    }
  return {
    ...workspace,
    source,
    marker_mm: source === 'paper' ? 80 : Number(IPHONE_12_PRO.marker_mm),
    screen_mm: source === 'paper' ? 0 : Number(IPHONE_12_PRO.screen_mm),
  }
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
type Shortcut = Pick<
  KeyboardEvent,
  | 'key'
  | 'repeat'
  | 'ctrlKey'
  | 'altKey'
  | 'metaKey'
  | 'shiftKey'
  | 'isComposing'
>
function plainKey(e: Shortcut, editing: boolean) {
  return (
    !editing &&
    !e.repeat &&
    !e.ctrlKey &&
    !e.altKey &&
    !e.metaKey &&
    !e.shiftKey &&
    !e.isComposing
  )
}
export function modeShortcut(e: Shortcut, editing: boolean) {
  return plainKey(e, editing) && e.key.toLowerCase() === 'm'
}
export function gripShortcut(e: Shortcut, editing: boolean, active: boolean) {
  if (!active || !plainKey(e, editing)) return null
  return e.key === 'ArrowUp' ? 'open' : e.key === 'ArrowDown' ? 'close' : null
}
export type HandGrip = {
  state:
    | 'free'
    | 'opening'
    | 'closing'
    | 'open'
    | 'closed'
    | 'paused'
    | 'limited'
    | 'stalled'
    | 'released'
  powered: boolean
  load: number
  peak: number
  limit: number
}
export type StackView = {
  teachingReady?: boolean
  trackedRing?: number[]
  cadMesh?: boolean
  rimOutline?: {points: number; center: number[]}
  rimDepth?: {points: number; sectors: number; rmsMm: number}
  ring?: number[]
  peg?: number[]
  riseMm: number
  ringFit?: number
  ringEdges?: boolean
  liftedRing?: number[]
  carryMode?: boolean
  carriedRing?: number[]
  lastRing?: number[]
  ringAgeMs?: number
  pegFit?: number
  pegEdges?: boolean
  ringRangeMm?: number
  pegRangeMm?: number
  supportPct?: number
  issues: string[]
}
type Geometry = {
  ring?: number[]
  peg?: number[]
  points?: number[][] | null
  cube?: number[]
}
export type PreviewFrame = Geometry & {
  label?: string
  pose: number[]
  xyz: number[]
  reachable?: boolean
  mm?: number
  degrees?: number
  opened?: boolean
  holding?: boolean
  estimated?: boolean
  time?: number
  query?: number
  missMm?: number
  gap?: number[]
}
export type Preview = Geometry & {
  transferId?: string
  feedback?: boolean
  graspWidthMm?: number
  bottleFit?: boolean
  clearanceMm?: number
  check?: {
    transitions: number
    closeTime: number | null
    releaseTime: number | null
    closeIndex?: number
    releaseIndex?: number
    gap?: number[]
    nearestMm: number | null
    problem: string
  }
  start: number[]
  origin?: number[]
  frames: PreviewFrame[]
  reason?: string
  queries?: number
  picked?: boolean
  attempts?: string[]
  retained?: boolean
  waypoints?: number[]
}
type TipComparison = {
  projected?: number[]
  estimated?: number[]
  residualMm?: number
  point?: number[]
  deltaMm?: number[]
  gapMm?: number
  gapPx?: number
}

export type Snapshot = {
  stack?: StackView | null
  ringSlot?: number | null
  ringCount?: number
  ringDemos?: { slot: number; id: string; count: number; seconds: number; issue: string }[]
  transferActive?: boolean
  transferFeedback?: {
    attempt: number
    queries: number
    lift: 'lifted' | 'miss' | 'unconfirmed' | null
    jawLoad?: number | null
  } | null
  scan?: {
    state:
      | 'idle'
      | 'ready'
      | 'countdown'
      | 'closing'
      | 'moving'
      | 'sampling'
      | 'fitting'
      | 'review'
      | 'rejected'
    path?: number[][]
    pickup?: boolean
    table?: {
      tiles: number
      pickupTiles: number
      rmsMm: number
      pickupRmsMm: number
      pickupDeltaMm: number
    } | null
    guide?: {
      deltaMm: number[]
      distanceMm: number
      count: number
      previous: boolean
    }
    clearance?: number
    index?: number
    accepted?: number
    reused?: boolean
    previousReport?: boolean
    observations?: (number[] | null)[]
    checks?: (TipComparison & {
      frames: number
      hits: number
      reason: string
    })[]
    startIssue?: string
    probe?: TipComparison & { message: string; done?: boolean }
    start?: number[]
    poses?: { name: string; angles: number[] }[]
    report?: {
      beforeMm?: number
      afterMm?: number
      heldMm?: number
      worstMm?: number
      modelOffsets?: number[]
      reachTrim?: number[]
      fixedLimit?: string
      excluded?: string[]
      routeMarginMm?: number
      pickupMm?: number
      pickupBeforeMm?: number
      pickupCount?: number
      used: number
      before: number
      after: number
      held: number
      worst: number
      forward: number
      right: number
      yaw: number
    }
  }
  savedSkill?: { state: 'saving' | 'saved' | 'error'; id?: string } | null
  previewId?: string | null
  queryNumber?: number
  queryLimit?: number

  method: 'paul' | 'hand'
  tracking: 'visible' | 'partial' | 'covered' | 'missing' | ''
  trackingQuality?: {
    trayCovered?: boolean
    trayShifted?: boolean
    trayPct?: number
    jawPct?: number
  } | null
  can?: {
    wallPixels: number
    diameterMm: number | null
    heightMm: number | null
  } | null
  bottle?: {
    wallPixels: number
    capVisible: boolean
    rimVisible?: boolean
    rimPixels?: number
    rimDiameterMm?: number | null
    padsAcrossRim?: boolean | null
    diameterMm: number | null
    heightMm: number | null
  } | null
  covered: number
  bridged: number
  workspace: Workspace & { pickup_fit?: boolean }
  modelFit?: boolean
  alternateWorkspace?: Workspace | null
  projection: Projection | null
  floor: number
  flatFallback: boolean
  blockYaw: number
  alignment: string
  locked?: boolean
  lockable?: boolean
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
  handKeys?: boolean
  handGrip?: HandGrip | null
  jawPowered?: boolean
  clawInput?: 'off' | 'aligning' | 'center' | 'waiting' | 'active'
  ports: string[]
  policy: boolean
  policyStatus: string
  calibration: string
  mounted: boolean
  rangesSaved?: boolean
  rangesOnly?: boolean
  rangeAngles?: (number | null)[]
  wearableControls?: {
    max_load: number
    gripper_max_load: number
    gripper_auto_hold: boolean
    load_stops_enabled: boolean
  } | null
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
export function partName(s?: Snapshot | null) {
  return s?.can ? 'Can' : s?.bottle ? 'Bottle' : 'Block'
}

export function targetHint(s: Snapshot) {
  if (!s.registered) return 'Waiting for table alignment.'
  if (s.trackingQuality?.trayShifted)
    return 'Tray outline no longer fits · ' + s.trackingQuality.trayPct + '% depth match. Outline the tray again.'
  if (s.trackingQuality?.trayCovered)
    return 'Tray covered · reveal the tray to verify its position.'
  if (s.covered && (s.tracking === 'missing' || s.tracking === 'covered'))
    return 'Waiting for the part to reappear · reveal it within 2 seconds.'
  const cylinder = s.can ?? s.bottle
  if (cylinder) {
    const name = partName(s)
    if (s.bottle?.rimVisible !== undefined) {
      if (s.tracking === 'covered') return 'Bottle covered · reveal the white body within 2 seconds.'
      if (s.tracking === 'missing' || !s.bottle.wallPixels)
        return s.targetIssues?.Block || 'Show the open rim and the full white side.'
      if (!s.bottle.rimVisible) return 'Tracking bottle body · rim hidden. Reveal the lip to restore the guide.'
      if (!s.labels.includes('Tray')) return 'Rim detected · select the tray.'
      if (s.tracking === 'partial') return 'Rim detected · bottle body partly visible.'
      const span = s.bottle.padsAcrossRim
      const guide = span === true
        ? 'Fingers appear to span the rim · check the grip'
        : span === false
          ? 'Check spacing · aim one finger inside and one outside'
          : 'Mint dots · one finger inside, one outside'
      if (!s.stableTargets) return 'Rim detected · checking stability…'
      if (s.reach?.includes(false))
        return guide + ' · ' + ['Rim', 'Tray'].filter((_, i) => !s.reach?.[i]).join(' & ') + ' beyond vertical reach.'
      return guide + ' · Rim ≈ ' + s.bottle.rimDiameterMm + ' mm across'
    }
    if (s.tracking === 'covered')
      return s.can
        ? 'Can covered. Reveal its side within 2 seconds during teaching.'
        : 'Bottle covered. Reveal the cap and body within 2 seconds during teaching.'
    if (s.tracking === 'partial') {
      if (s.can) {
        if (!s.labels.includes('Tray')) return 'Can partly visible · check the tray in Mask.'
        return s.phase === 'teaching'
          ? 'Tracking visible can wall · ' + s.can.wallPixels + ' depth pixels'
          : 'Partial can · show the curved side from base to rim.'
      }
      return s.bottle?.capVisible
        ? 'Cap visible · wall unclear. Show the white body down to the base.'
        : 'Wall visible · cap hidden. Reveal the cap for a full match.'
    }
    if (s.tracking !== 'visible' || !cylinder.wallPixels)
      return s.targetIssues?.Block || 'Looking for the ' + name.toLowerCase() + ' wall…'
    if (!s.labels.includes('Tray'))
      return s.targetIssues?.Tray && s.targetIssues.Tray !== 'Click to select.'
        ? 'Tray · ' + s.targetIssues.Tray
        : name + ' found. Select the tray.'
    const body = s.can
      ? 'Can · Ø ' + cylinder.diameterMm + ' × ' + cylinder.heightMm + ' mm'
      : 'Cap + wall · Ø ' + cylinder.diameterMm + ' mm'
    if (s.reach?.includes(false))
      return body + ' · ' + [name, 'Tray'].filter((_, i) => !s.reach?.[i]).join(' & ') + ' beyond vertical reach.'
    if (!s.stableTargets) return body + ' · Checking stability…'
    return body + (s.can ? ' · Hand teaching & 3D preview' : ' · ' + cylinder.heightMm + ' mm tall')
  }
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

// The measured track has uneven timestamps. Predictions are ordered waypoints
// without timing, so their display speed is illustrative.
export function duration(p: Preview) {
  return (
    p.frames.at(-1)?.time ??
    (p.queries ? Math.max(2, p.frames.length * 0.125) : 3.9)
  )
}

export function sampleScene(p: Preview, fraction: number) {
  const frames = p.frames,
    f = Math.min(1, Math.max(0, fraction))
  let i = Math.min(frames.length - 1, Math.floor(f * frames.length))
  let blend = f * frames.length - i
  if (frames.at(-1)?.time !== undefined) {
    const seconds = duration(p) * f
    i = frames.findIndex((frame) => frame.time! >= seconds)
    if (i < 0) i = frames.length - 1
    const prev = frames[i - 1]?.time ?? 0
    blend = (seconds - prev) / Math.max(1e-9, frames[i].time! - prev)
  }
  const current = frames[i],
    previous = frames[i - 1]
  const index = i + Math.round(blend)
  const nearest = frames[index - 1]
  const before = previous?.pose ?? p.start
  const lerp = (a: number[], b: number[]) =>
    b.map((v, j) => a[j] + blend * (v - a[j]))
  const a = previous?.cube ?? p.cube,
    b = current.cube
  const cube =
    a && b
      ? [
          ...lerp(a.slice(0, 3), b.slice(0, 3)),
          ...new Quaternion()
            .fromArray(a, 3)
            .slerp(new Quaternion().fromArray(b, 3), blend)
            .toArray(),
        ]
      : undefined
  // Only the simulated and predicted points keep vertex correspondence.
  let points = nearest?.points ?? p.points
  const from = previous?.points ?? p.points
  if ((p.queries || cube) && from && current.points) {
    points = [lerp(from[0], current.points[0]), from[1]]
  }
  const priorRing = previous?.ring ?? p.ring
  return {
    ring: priorRing && current.ring ? lerp(priorRing, current.ring) : undefined,
    pose: lerp(before, current.pose),
    points,
    cube,
    index,
    frame: nearest,
  }
}

export function samplePreview(p: Preview, fraction: number) {
  return sampleScene(p, fraction).pose
}

export function outcome(p: Preview) {
  switch (p.reason) {
    case 'missed': {
      const gap = p.frames.find((f) => f.missMm != null)?.missMm
      return (
        'The jaws closed without the part' +
        (gap != null
          ? ' · first close ' + gap + ' mm from the nearest part point'
          : '')
      )
    }
    case 'over_tray':
      return 'Released over the tray'
    case 'released':
      return 'Released outside the tray'
    case 'unreachable':
      return 'Stopped at the arm’s reach limit'
    case 'table':
      return 'Stopped at the tabletop'
    case 'stalled':
      return 'Stopped after four predictions with little movement'
    case 'limit':
      return p.picked
        ? 'Still holding the part at the step limit'
        : 'No pickup before the step limit'
    default:
      return 'First prediction only · longer previews need the updated controller'
  }
}
