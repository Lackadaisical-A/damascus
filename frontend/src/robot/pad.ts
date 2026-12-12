import type { Point } from '../config'

// Matches tools/train_pad.py. Each layer has output channels, kernel size,
// stride and dilation. PyTorch serialized OIHW weights followed by biases.
const layers = [
  [12, 5, 2, 1],
  [16, 3, 1, 1],
  [24, 3, 2, 1],
  [24, 3, 1, 1],
  [24, 3, 1, 2],
  [24, 3, 1, 3],
  [1, 1, 1, 1],
]
const size = 96

export function heatmap(input: Float32Array, weights: Float32Array) {
  if (input.length !== size ** 2) throw Error('Invalid pad crop')
  let w = size,
    channels = 1,
    offset = 0
  for (const [count, kernel, step, dilation] of layers) {
    const side = w / step
    const out = new Float32Array(side * side * count)
    const bias = offset + channels * count * kernel ** 2
    if (bias + count > weights.length) throw Error('Incomplete pad weights')
    for (let c = 0; c < count; c++) {
      const start = c * side * side
      out.fill(weights[bias + c], start, start + side * side)
      for (let k = 0; k < channels; k++) {
        for (let row = 0; row < kernel; row++) {
          const dy = (row - (kernel >> 1)) * dilation
          for (let col = 0; col < kernel; col++) {
            const dx = (col - (kernel >> 1)) * dilation
            const factor = weights[offset++]
            // Skip the zero padding. Walk contiguous output rows.
            const left = Math.max(0, Math.ceil(-dx / step))
            const right = Math.min(side, Math.ceil((w - dx) / step))
            for (let y = 0; y < side; y++) {
              const sy = y * step + dy
              if (sy < 0 || sy >= w) continue
              let i = (k * w + sy) * w + left * step + dx
              let j = start + y * side + left
              for (let x = left; x < right; x++, i += step)
                out[j++] += input[i] * factor
            }
          }
        }
      }
    }
    if (count !== 1)
      for (let i = 0; i < out.length; i++) out[i] = Math.max(0, out[i])
    offset = bias + count
    input = out
    w = side
    channels = count
  }
  if (offset !== weights.length) throw Error('Invalid pad weights')
  return input
}

// Use the local centroid of the strongest response. Reject a second
// competing landmark outside the immediate neighbourhood of this peak.
export function peakPoint(map: Float32Array) {
  const peak = Math.max(...map)
  if (!Number.isFinite(peak) || peak < 3.5) return null
  const best = map.indexOf(peak)
  const col = best % 24,
    row = Math.floor(best / 24)
  let x = 0,
    y = 0,
    total = 0,
    other = -Infinity
  for (let i = 0; i < map.length; i++) {
    const u = i % 24,
      v = Math.floor(i / 24)
    const distance = Math.max(Math.abs(u - col), Math.abs(v - row))
    if (distance > 2) other = Math.max(other, map[i])
    if (distance > 1) continue
    const weight = Math.exp(map[i] - peak)
    x += u * weight
    y += v * weight
    total += weight
  }
  if (peak - other < 0.75) return null
  return { x: (x / total) * 4, y: (y / total) * 4, margin: peak - other, peak }
}

export type PadView = {
  pad: Point
  wrist: Point
  side: Point
  pixelsPerMm: number
}

// Normalize scale, projected wrist axis and handedness in the RGB image.
// The crop can be offset from the visible pad because alignment is uncertain.
export function findPad(
  image: Pick<ImageData, 'width' | 'height' | 'data'>,
  { pad, wrist, side, pixelsPerMm }: PadView,
  weights: Float32Array,
): Point | null {
  const dx = pad.x - wrist.x,
    dy = pad.y - wrist.y
  const length = Math.hypot(dx, dy)
  const shift = 2.2 * pixelsPerMm
  if (!(shift > 0 && Number.isFinite(shift) && length > 12 * shift)) return null
  const sign = Math.sign((side.x - pad.x) * dy - (side.y - pad.y) * dx)
  if (!sign) return null
  const toPixel = (x: number, y: number) => ({
    x: pad.x + ((sign * dy * (x - 48) + dx * (y - 56)) * shift) / length,
    y: pad.y + ((-sign * dx * (x - 48) + dy * (y - 56)) * shift) / length,
  })
  const { width, height, data } = image
  const red = new Float32Array(size ** 2)
  for (let i = 0; i < red.length; i++) {
    const { x, y } = toPixel(i % size, Math.floor(i / size))
    if (x < 0 || x >= width - 1 || y < 0 || y >= height - 1) continue
    const u = Math.floor(x),
      v = Math.floor(y)
    const a = x - u,
      b = y - v
    const sample = (channel: number) => {
      const j = (v * width + u) * 4 + channel,
        k = j + 4 * width
      return (
        (1 - b) * ((1 - a) * data[j] + a * data[j + 4]) +
        b * ((1 - a) * data[k] + a * data[k + 4])
      )
    }
    const r = sample(0),
      g = sample(1),
      blue = sample(2)
    if (r > g * 1.35 && r > blue * 1.18 && r > g + 30 && r > blue + 16)
      red[i] = r
  }
  // Vary the red cut-off to test robustness to shadows and highlights.
  const candidates = []
  for (const threshold of [74, 84, 94]) {
    const mask = red.map((value) => Number(value > threshold))
    if (!mask.includes(1)) continue
    const p = peakPoint(heatmap(mask, weights))
    if (!p) continue
    let support = 0
    for (let i = 0; i < mask.length; i++) {
      if (
        mask[i] &&
        ((i % size) - p.x) ** 2 + (Math.floor(i / size) - p.y) ** 2 < 16
      )
        support++
    }
    if (support >= 4) candidates.push(p)
  }
  if (candidates.length < 2) return null
  // With only two usable masks, require stronger separation from other peaks.
  if (
    !candidates.some(
      (p) =>
        p.margin >= 1.25 ||
        (candidates.length === 3 && p.margin >= 1 && p.peak >= 4.2),
    )
  )
    return null
  const x = candidates.reduce((s, p) => s + p.x, 0) / candidates.length
  const y = candidates.reduce((s, p) => s + p.y, 0) / candidates.length
  if (candidates.some((p) => Math.hypot(p.x - x, p.y - y) > 2)) return null
  const point = toPixel(x, y)
  if (point.x < 0 || point.x >= width || point.y < 0 || point.y >= height)
    return null
  return point
}
