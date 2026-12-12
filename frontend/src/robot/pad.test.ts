/// <reference types="node" />
import { readFileSync } from 'node:fs'
import { expect, it } from 'vitest'
import { findPad, heatmap, peakPoint, type PadView } from './pad'

const bytes = readFileSync(new URL('./pad.f32', import.meta.url))
const weights = new Float32Array(
  bytes.buffer,
  bytes.byteOffset,
  bytes.byteLength / 4,
)
const view: PadView = {
  pad: { x: 48, y: 56 },
  wrist: { x: 48, y: 10 },
  side: { x: 60, y: 56 },
  pixelsPerMm: 1 / 2.2,
}

// Simplified silhouette from a held-out synthetic mesh projection. Every
// row of the profile specifies y, left edge, exclusive right edge.
function jawMask() {
  const profile = [
    [18, 65, 70],
    [22, 55, 78],
    [27, 46, 79],
    [31, 45, 81],
    [39, 47, 83],
    [55, 59, 84],
    [60, 67, 81],
    [68, 69, 80],
    [74, 72, 78],
    [76, 74, 75],
  ]
  const mask = new Float32Array(96 ** 2)
  for (let i = 1; i < profile.length; i++) {
    const [start, left, right] = profile[i - 1],
      [end, l, r] = profile[i]
    for (let y = start; y <= end; y++) {
      const t = (y - start) / (end - start)
      mask.fill(
        1,
        y * 96 + Math.ceil(left + (l - left) * t),
        y * 96 + Math.ceil(right + (r - right) * t),
      )
    }
  }
  return mask
}

function rgb(mask: Float32Array, mirror = false) {
  const data = new Uint8ClampedArray(96 * 96 * 4)
  mask.forEach((v, i) => {
    const x = i % 96,
      y = Math.floor(i / 96)
    if (v) data[4 * (y * 96 + (mirror ? 96 - x : x))] = 214
  })
  return { width: 96, height: 96, data }
}

it('matches the exported PyTorch model for a synthetic gripper', () => {
  const logits = heatmap(jawMask(), weights)
  expect(logits).toHaveLength(576)
  expect(logits[18 * 24 + 18]).toBeCloseTo(5.15355, 2)
  expect(logits[12 * 24 + 10]).toBeCloseTo(-12.06215, 2)
  expect(logits[0]).toBeCloseTo(-8.23503, 2)
  expect(Math.abs(peakPoint(logits)!.x - 72)).toBeLessThan(2)
  expect(() => heatmap(jawMask(), weights.subarray(1))).toThrow()
})

it('finds the finger away from the projected cross and follows wrist roll', () => {
  const a = findPad(rgb(jawMask()), view, weights)
  const b = findPad(
    rgb(jawMask(), true),
    { ...view, side: { x: 36, y: 56 } },
    weights,
  )
  expect(a).not.toBeNull()
  expect(b).not.toBeNull()
  expect(Math.hypot(a!.x - 73.69, a!.y - 71.96)).toBeLessThan(4)
  expect(b!.x).toBeCloseTo(96 - a!.x)
  expect(b!.y).toBeCloseTo(a!.y)
})

it('declines blank, rectangular, ambiguous and foreshortened inputs', () => {
  const mask = new Float32Array(96 ** 2)
  expect(findPad(rgb(mask), view, weights)).toBeNull()
  for (let y = 30; y < 70; y++) mask.fill(1, y * 96 + 30, y * 96 + 65)
  expect(findPad(rgb(mask), view, weights)).toBeNull()
  expect(
    findPad(rgb(jawMask()), { ...view, wrist: view.pad }, weights),
  ).toBeNull()
  const logits = new Float32Array(576)
  logits[16] = 3.4
  expect(peakPoint(logits)).toBeNull()
  logits[16] = 4.1
  logits[48] = 4
  expect(peakPoint(logits)).toBeNull()
})
