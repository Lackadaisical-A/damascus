import { Vector3 } from 'three'
import { projectArm } from './alignment'
import type { Snapshot, StackView } from './config'

// Setup aids only, in base_link millimetres. Neither the predictor nor the
// physical path check receives these coordinates. Reverse moves both parts.
export const ringStarts = {
  Reverse: [209, 147],
  Long: [235, -45],
  Diagonal: [265, 35],
  Short: [223, 55],
} as const
export type RingStart = keyof typeof ringStarts
type Camera = Pick<Snapshot, 'projection' | 'workspace' | 'floor' | 'registered'>
const parts = ['ring', 'peg'] as const

export function spacingMm({ ring, peg }: StackView) {
  if (!ring || !peg) return
  return Math.round(1000 * Math.hypot(ring[0] - peg[0], ring[1] - peg[1]))
}

// Project the horizontal screening ranges in stack_vision, clipped at the
// forward boundary. The mesh sweep and the start pose still need a live check.
export function placementZones({ projection, workspace, floor, registered }: Camera, riseMm: number) {
  if (!registered || !projection) return []
  const { pivotX } = projection
  return parts.flatMap(part => {
    const z = floor + (part === 'ring' ? riseMm / 1000 : 0)
    const arc = (r: number) => {
      const limit = Math.acos((0.195 - pivotX) / r)
      return Array.from({ length: 49 }, (_, i) => {
        const a = limit * (i / 24 - 1)
        return new Vector3(pivotX + r * Math.cos(a), r * Math.sin(a), z)
      })
    }
    const points = projectArm(projection, workspace, workspace, [
      ...arc(part === 'ring' ? 0.240 : 0.253), ...arc(0.165).reverse(),
    ])
    if (!points.length) return []
    const outline = points.map(p => [p.x * 1280, p.y * 720].join(',')).join(' ')
    return [{ part, outline }]
  })
}

export function placementTargets(start: RingStart) {
  const ring = ringStarts[start]
  const peg = start === 'Reverse' ? [232, -10] : [217, 176]
  return {
    ring, peg,
    span: Math.round(Math.hypot(ring[0] - peg[0], ring[1] - peg[1])),
  }
}

export function placementMarks(
  { projection, workspace, floor, registered }: Camera,
  view: StackView,
  start: RingStart | 'Free',
) {
  if (!projection || !registered) return []
  const targets = start === 'Free' ? null : placementTargets(start)
  return parts.flatMap(part => {
    const measured = view[part]
    const target = targets?.[part] ?? measured?.map(v => v * 1000)
    if (!target) return []
    const [x, y] = target
    const z = floor + (part === 'ring' ? view.riseMm + 9 : 3) / 1000
    const radius = part === 'ring' ? 20 : 45
    const edge = Array.from({ length: 48 }, (_, i) => {
      const a = i * 2 * Math.PI / 48
      return new Vector3((x + radius * Math.cos(a)) / 1000, (y + radius * Math.sin(a)) / 1000, z)
    })
    const points = projectArm(projection, workspace, workspace, [
      new Vector3(x / 1000, y / 1000, z), ...edge,
    ])
    if (!points.length) return []
    const offset = measured && targets ? Math.round(Math.hypot(measured[0] * 1000 - x, measured[1] * 1000 - y)) : undefined
    return [{
      part, offset,
      x: points[0].x * 1280,
      y: points[0].y * 720,
      outline: points.slice(1).map(p => [p.x * 1280, p.y * 720].join(',')).join(' '),
    }]
  })
}
