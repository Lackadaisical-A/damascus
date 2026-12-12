import { expect, it } from 'vitest'
import {
  IPHONE_12_PRO,
  markerRight,
  modeShortcut,
  objectPixel,
  samplePreview,
  targetHint,
  type Snapshot,
} from './config'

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
