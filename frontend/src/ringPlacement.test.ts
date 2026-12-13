import { expect, it } from 'vitest'
import { placementMarks, placementTargets, placementZones, spacingMm } from './ringPlacement'

const camera = {
  projection: {
    eye: [0, 0, 1],
    rays: [[1, 0, -0.5], [0, -1, 0.5], [0, 0, -1]],
    pivotX: 0.0388353, pivotZ: 0.0624,
  },
  workspace: { height: 181, forward: 131, right: -268, travel: 0, marker_mm: 75, screen_mm: 0, yaw: 168 },
  registered: true,
  floor: -0.1834,
}
const view = {
  ring: [0.235, -0.045, camera.floor], peg: [0.214, 0.18, camera.floor],
  issues: [], riseMm: 0,
}

it('keeps one common peg in reach and varies the pickup by ten centimetres', () => {
  const starts = [placementTargets('Long'), placementTargets('Diagonal'), placementTargets('Short')]
  for (const target of starts) {
    expect(target.peg).toEqual(starts[0].peg)
    expect(target.span).toBeGreaterThanOrEqual(118)
    for (const part of ['ring', 'peg'] as const) {
      const [x, y] = target[part]
      expect(x).toBeGreaterThanOrEqual(195)
      expect(Math.hypot(x - 38.8353, y)).toBeGreaterThanOrEqual(165)
      expect(Math.hypot(x - 38.8353, y)).toBeLessThanOrEqual(part === 'peg' ? 253 : 240)
    }
  }
  expect(starts.map(t => t.span)).toEqual([222, 149, 121])
  expect(starts[2].ring[1] - starts[0].ring[1]).toBe(100)
})

it('suggests a reversed carry by changing both targets while retaining the measured scene', () => {
  const before = placementTargets('Short')
  const reverse = placementTargets('Reverse')
  expect(reverse.span).toBe(159)
  expect(reverse.ring[1]).toBeGreaterThan(reverse.peg[1])
  expect(before.ring[1]).toBeLessThan(before.peg[1])
  const a = placementMarks(camera, view, 'Short')
  const b = placementMarks(camera, view, 'Reverse')
  expect(b[0].y).toBeLessThan(a[0].y)
  expect(b[1].y).toBeGreaterThan(a[1].y)
  expect(view.peg).toEqual([0.214, 0.18, camera.floor])
})

it('projects the correct elevation and reports measured plan-view offsets only', () => {
  const [ring, peg] = placementMarks(camera, view, 'Long')
  expect(ring.x).toBeCloseTo(1280 * (0.5 + 0.235 / (1 - camera.floor - 0.009)))
  expect(ring.y).toBeCloseTo(720 * (0.5 + 0.045 / (1 - camera.floor - 0.009)))
  expect([ring.offset, peg.offset]).toEqual([0, 5])
  const raised = placementMarks(camera, { ...view, riseMm: 30 }, 'Long')
  expect(raised[0].x).toBeGreaterThan(ring.x)
  expect(raised[1]).toEqual(peg)
  const diagonal = placementMarks(camera, view, 'Diagonal')
  expect(diagonal[0].offset).toBe(85)
  expect(diagonal[1]).toEqual(peg)
  expect(view.ring).toEqual([0.235, -0.045, camera.floor])
})

it('hides unregistered guides and never reports a carried or last-seen ring as grounded', () => {
  expect(placementMarks({ ...camera, registered: false }, view, 'Long')).toEqual([])
  expect(placementMarks({ ...camera, projection: null }, view, 'Long')).toEqual([])
  const hidden = { ...view, ring: undefined, lastRing: view.ring, carriedRing: view.ring }
  expect(placementMarks(camera, hidden, 'Long')[0].offset).toBeUndefined()
})

it('follows both measured positions in Free and hides missing parts', () => {
  const live = { ...view, ring: [0.2123, 0.0176, camera.floor], peg: [0.2048, 0.1704, camera.floor] }
  const [ring, peg] = placementMarks(camera, live, 'Free')
  expect(ring.x).toBeCloseTo(1280 * (0.5 + 0.2123 / (1 - camera.floor - 0.009)))
  expect(peg.y).toBeCloseTo(720 * (0.5 - 0.1704 / (1 - camera.floor - 0.003)))
  expect(spacingMm(live)).toBe(153)
  const partial = { ...live, ring: undefined, lastRing: live.ring }
  expect(placementMarks(camera, partial, 'Free')).toEqual([peg])
  expect(spacingMm(partial)).toBeUndefined()
  expect(placementZones({ ...camera, registered: false }, 0)).toEqual([])
  const [pickup, release] = placementZones(camera, 0)
  expect(pickup.outline).not.toBe(release.outline)
  expect(placementZones(camera, 30)[1]).toEqual(release)
})
