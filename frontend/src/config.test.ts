import { expect, it } from 'vitest'
import {
  IPHONE_12_PRO,
  markerSource,
  markerWorkspace,
  markerRight,
  modeShortcut,
  gripShortcut,
  objectPixel,
  samplePreview,
  sampleScene,
  duration,
  outcome,
  targetHint,
  type Snapshot,
} from './config'

it('scrubs the taught surface and gripper at irregular measurement times', () => {
  const display = {
    start: [0],
    points: [[1], [2]],
    frames: [
      {
        time: 0.25,
        pose: [10],
        xyz: [0, 0, 0],
        points: [[3], [4]],
        estimated: true,
      },
      { time: 1, pose: [13], xyz: [0, 0, 1], points: [[5], [6]] },
    ],
  }
  expect(duration(display)).toBe(1)
  expect(sampleScene(display, 0).points).toEqual(display.points)
  expect(sampleScene(display, 0.25).frame?.estimated).toBe(true)
  expect(sampleScene(display, 0.5).pose).toEqual([11])
  expect(sampleScene(display, 0.5).points).toEqual([[3], [4]])
  expect(sampleScene(display, 1).points).toEqual([[5], [6]])
})

it('keeps the ring on its path while the jaws open and the ring drops', () => {
  const route = {
    start: [0], ring: [0.2, 0.1, 0.075],
    frames: [
      {time: 1, pose: [12], xyz: [0, 0, 0], ring: [0.2, 0.1, 0.075]},
      {time: 2, pose: [12], xyz: [0, 0, 0], ring: [0.2, 0.1, 0.005]},
    ],
  }
  expect(sampleScene(route, 0.25).ring).toEqual(route.ring)
  expect(sampleScene(route, 0.75).ring?.[2]).toBeCloseTo(0.04)
  expect(sampleScene(route, 1).ring?.[2]).toBeCloseTo(0.005)
})

it('moves the predicted cube and its cloud in sync and distinguishes a stall', () => {
  const p = {
    start: [0],
    queries: 2,
    points: [[0], [20]],
    cube: [0, 0, 0, 0, 0, 0, 1],
    reason: 'stalled',
    frames: [
      {
        pose: [4],
        xyz: [1, 0, 0],
        points: [[10], [20]],
        cube: [2, 0, 0, 0, 0, 1, 0],
      },
    ],
  }
  const pose = sampleScene(p, 0.5)
  expect(pose.cube?.[0]).toBe(1)
  expect(pose.cube?.[5]).toBeCloseTo(Math.SQRT1_2)
  expect(pose.points).toEqual([[5], [20]])
  expect(pose.pose).toEqual([2])
  expect(outcome(p)).toContain('little movement')
  expect(outcome({ ...p, reason: 'missed' })).toContain('without the part')
  expect(
    outcome({
      ...p,
      reason: 'missed',
      frames: [{ ...p.frames[0], missMm: 34 }],
    }),
  ).toContain('34 mm')
  expect(outcome({ ...p, reason: 'over_tray' })).toContain('over the tray')
})

it('distinguishes a bottle wall from just the cap', () => {
  const s = {
    registered: true,
    stableTargets: true,
    tracking: 'visible',
    labels: ['Block', 'Tray'],
    bottle: { diameterMm: 34, heightMm: 70, wallPixels: 230, capVisible: true },
  } as Snapshot
  expect(targetHint(s)).toContain('Cap + wall · Ø 34 mm')
  expect(targetHint({ ...s, tracking: 'partial' })).toContain('wall unclear')
  expect(targetHint({ ...s, tracking: 'partial', bottle: { ...s.bottle!, capVisible: false } })).toContain('cap hidden')
  expect(targetHint({ ...s, reach: [true, false] })).toContain('Tray beyond vertical reach')
  expect(targetHint({ ...s, labels: ['Block'] })).toContain('Select the tray')
  expect(targetHint({ ...s, tracking: 'missing', targetIssues: { Block: 'Check cap' } })).toBe('Check cap')
})

it('distinguishes a shifted tray from a tray or part covered by fingers', () => {
  const s = { registered: true, tracking: 'missing', covered: 3 } as Snapshot
  expect(targetHint(s)).toContain('reappear')
  expect(targetHint({ ...s, trackingQuality: { trayCovered: true } })).toContain('Tray covered')
  expect(targetHint({ ...s, trackingQuality: { trayShifted: true, trayPct: 28 } })).toContain('28% depth match')
})

it('keeps the open rim guide separate from the bottle body and the tray', () => {
  const s = {
    registered: true,
    stableTargets: true,
    tracking: 'visible',
    labels: ['Block', 'Tray'],
    bottle: { diameterMm: 76, heightMm: 216, wallPixels: 12000, capVisible: false,
      rimVisible: true, rimDiameterMm: 61, rimPixels: 640 },
  } as Snapshot
  expect(targetHint(s)).toContain('one finger inside, one outside')
  expect(targetHint({ ...s, bottle: { ...s.bottle!, padsAcrossRim: true } })).toContain('appear to span')
  expect(targetHint({ ...s, bottle: { ...s.bottle!, padsAcrossRim: false } })).toContain('Check spacing')
  expect(targetHint({ ...s, reach: [false, true] })).toContain('Rim beyond vertical reach')
  expect(targetHint({ ...s, tracking: 'partial', bottle: { ...s.bottle!, rimVisible: false } })).toContain('rim hidden')
  expect(targetHint({ ...s, labels: ['Block'] })).toContain('select the tray')
})

it('shows the measured can and tray without asking for a colored cap', () => {
  const s = {
    registered: true,
    stableTargets: true,
    tracking: 'visible',
    labels: ['Block', 'Tray'],
    can: { diameterMm: 60, heightMm: 150, wallPixels: 2400 },
  } as Snapshot
  expect(targetHint(s)).toContain('Can · Ø 60 × 150 mm')
  expect(targetHint({ ...s, tracking: 'partial' })).toContain('curved side')
  expect(targetHint({ ...s, tracking: 'partial', phase: 'teaching' })).toContain('2400 depth pixels')
  expect(targetHint({ ...s, tracking: 'partial', labels: ['Block'] })).toContain('check the tray')
  expect(targetHint({ ...s, tracking: 'covered' })).toContain('Can covered')
  expect(targetHint({ ...s, labels: ['Block'] })).toContain('Select the tray')
  expect(targetHint({ ...s, reach: [false, true] })).toContain('Can beyond vertical reach')
  expect(targetHint({ ...s, tracking: 'missing', targetIssues: { Block: 'Show side' } })).toBe('Show side')
})

it('distinguishes automatic color matches from the selected part', () => {
  const s = {
    registered: true,
    changeable: true,
    stableTargets: true,
    labels: ['Block', 'Tray'],
  } as Snapshot
  expect(targetHint(s)).toContain('Auto')
  expect(targetHint({ ...s, manualTargets: true })).toContain('your selection')
  expect(
    targetHint({ ...s, manualTargets: true, tracking: 'partial' }),
  ).toContain('Partial match')
  expect(
    targetHint({
      ...s,
      manualTargets: true,
      tracking: 'partial',
      phase: 'teaching',
    }),
  ).toContain('color and depth')
  expect(
    targetHint({ ...s, manualTargets: true, tracking: 'covered', covered: 2 }),
  ).toContain('2 s')
})

it('samples the right image pixel and ignores letterbox clicks', () => {
  const rect = { left: 10, top: 40, width: 800, height: 600 }
  expect(objectPixel(rect, 210, 340, 1280, 720)).toEqual({ x: 0.25, y: 0.5 })
  expect(objectPixel(rect, 410, 50, 1280, 720)).toBeNull()
  expect(objectPixel({ ...rect, width: 1500 }, 20, 340, 1280, 720)).toBeNull()
  expect(objectPixel(rect, 410, 340, 0, 0)).toBeNull()
})

it('scales the iPhone target from the displayed black border', () => {
  expect(IPHONE_12_PRO).toEqual({ marker_mm: '48.45', screen_mm: '7.4' })
})

it('switches between measured paper and phone while sharing the mount and rail', () => {
  const phone = {
    marker_mm: 49,
    screen_mm: 8,
    forward: 12,
    right: -30,
    yaw: 25,
    travel: 10,
    height: 184.15,
  }
  const paper = markerWorkspace({ workspace: phone }, 'paper')
  expect(paper).toEqual({
    ...phone,
    source: 'paper',
    marker_mm: 80,
    screen_mm: 0,
  })
  expect(markerSource(paper)).toBe('paper')
  const measured = {
    ...paper,
    marker_mm: 75,
    forward: 88,
    yaw: 90,
    height: 183,
    travel: 50,
  }
  const back = markerWorkspace(
    { workspace: measured, alternateWorkspace: phone },
    'phone',
  )
  expect(back).toEqual({ ...phone, source: 'phone', height: 183, travel: 50 })
  expect(markerSource(back)).toBe('phone')
  expect(
    markerWorkspace({ workspace: back, alternateWorkspace: measured }, 'paper'),
  ).toEqual(measured)
  expect(markerWorkspace({ workspace: paper }, 'phone')).toMatchObject({
    marker_mm: 48.45,
    screen_mm: 7.4,
  })
})

it('keeps the marker fixed when the carriage parks right or left of home', () => {
  expect(markerRight({ right: 150, travel: 40 })).toBe(110)
  expect(markerRight({ right: 150, travel: -40 })).toBe(190)
  expect(markerRight({ right: 50, travel: 90 })).toBe(-40)
})
import { jointAngles, MODEL_JOINTS } from './robot/so101'

it('only switches with a single unmodified M outside text fields and dialogs', () => {
  const key = {
    key: 'm',
    repeat: false,
    isComposing: false,
    shiftKey: false,
    altKey: false,
    metaKey: false,
    ctrlKey: false,
  }
  expect(modeShortcut(key, false)).toBe(true)
  expect(modeShortcut(key, true)).toBe(false)
  expect(modeShortcut({ ...key, key: 'x' }, false)).toBe(false)
  for (const flag of [
    'repeat',
    'isComposing',
    'shiftKey',
    'altKey',
    'metaKey',
    'ctrlKey',
  ]) {
    expect(modeShortcut({ ...key, [flag]: true }, false)).toBe(false)
  }
})

it('only plain arrow taps operate the hand-teaching gripper', () => {
  const key = {
    key: 'ArrowDown',
    repeat: false,
    isComposing: false,
    shiftKey: false,
    altKey: false,
    metaKey: false,
    ctrlKey: false,
  }
  expect(gripShortcut(key, false, true)).toBe('close')
  expect(gripShortcut({ ...key, key: 'ArrowUp' }, false, true)).toBe('open')
  expect(gripShortcut({ ...key, key: 'ArrowLeft' }, false, true)).toBeNull()
  expect(gripShortcut(key, true, true)).toBeNull()
  expect(gripShortcut(key, false, false)).toBeNull()
  for (const flag of [
    'repeat',
    'isComposing',
    'shiftKey',
    'altKey',
    'metaKey',
    'ctrlKey',
  ]) {
    expect(gripShortcut({ ...key, [flag]: true }, false, true)).toBeNull()
  }
})

it('interpolates between the observed stance and each policy pose', () => {
  const frame = (n: number) => ({
    pose: [n, n * 2],
    xyz: [0, 0, 0],
    reachable: true,
    mm: 0,
    degrees: 0,
  })
  const prediction = { start: [0, 0], frames: [frame(2), frame(4)] }
  expect(samplePreview(prediction, -1)).toEqual([0, 0])
  expect(samplePreview(prediction, 0.25)).toEqual([1, 2])
  expect(samplePreview(prediction, 0.5)).toEqual([2, 4])
  expect(samplePreview(prediction, 1)).toEqual([4, 8])
})

it('converts telemetry into bounded URDF angles and rejects invalid telemetry', () => {
  const limits = Object.fromEntries(
    MODEL_JOINTS.map((name) => [name, { lower: -1, upper: 1 }]),
  )
  const q = jointAngles([30, 180, 0, -180, 0, 75], limits)
  expect(q.shoulder_pan).toBeCloseTo(Math.PI / 6)
  expect(q.shoulder_lift).toBe(1)
  expect(q.wrist_flex).toBe(-1)
  expect(q.gripper).toBe(0.5)
  expect(() => jointAngles([NaN, 0, 0, 0, 0, 0], limits)).toThrow()
})
