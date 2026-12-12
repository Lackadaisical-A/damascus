import { expect, it } from 'vitest'
import {
  estimateBase,
  measuredBase,
  outlinePixels,
  projectArm,
  viewChanged,
} from './alignment'
import { Vector3 } from 'three'

const workspace = {
  height: 184.15,
  travel: 0,
  forward: 0,
  right: 150,
  marker_mm: 48.45,
  screen_mm: 7.4,
  yaw: 0,
}
const projection = {
  eye: [0, 0, 1],
  rays: [
    [1, 0, -0.5],
    [0, -1, 0.5],
    [0, 0, -1],
  ],
  pivotX: 0.0388353,
  pivotZ: 0.0624,
}
const context = { projection, workspace, floor: -0.18655 }
const pivot = { x: 0.5, y: 0.5 }
it('projects the measured arm through the proposed base alignment without modifying the pose', () => {
  const tcp = new Vector3(0.2, -0.1, 0)
  expect(projectArm(projection, workspace, workspace, [tcp])).toEqual([
    { x: 0.7, y: 0.6 },
  ])
  const draft = { ...workspace, forward: 100, right: 0, yaw: 90 }
  const [p] = projectArm(projection, workspace, draft, [tcp])
  expect(p.x).toBeCloseTo(0.5 + projection.pivotX - 0.1)
  expect(p.y).toBeCloseTo(0.5 + 0.15 + 0.1 - projection.pivotX)
  expect(tcp.toArray()).toEqual([0.2, -0.1, 0])
  expect(
    projectArm(projection, workspace, workspace, [new Vector3(0, 0, 1.2)]),
  ).toEqual([])
})
const edge = [
  { x: 0.25, y: 0.3 },
  { x: 0.75, y: 0.3 },
]
it('uses orthogonal inch measurements without clicking the pivot or doubling rail travel', () => {
  const scene = { ...context, workspace: { ...workspace, travel: 22 } }
  const sideRail = edge.map((p) => ({ x: p.y, y: p.x }))
  for (const rail of [[], sideRail, [...sideRail].reverse()]) {
    expect(
      measuredBase(scene, '6.75', '11.5', 'in', rail, false),
    ).toMatchObject({
      workspace: { forward: 171.45, right: 314.1, yaw: 0 },
    })
  }
  expect(measuredBase(scene, '', '292.1', 'mm', [], false)).toHaveProperty(
    'error',
  )
  expect(measuredBase(scene, '2000', '292.1', 'mm', [], false)).toHaveProperty(
    'error',
  )
  expect(measuredBase(scene, '0', '100', 'mm', [edge[0]], false)).toBeNull()
  expect(measuredBase(scene, '0', '100', 'mm', sideRail, true)).toMatchObject({
    workspace: { yaw: -180 },
  })
})
it('holds a draft during brief marker loss but disallows saving with a changed view', () => {
  expect(viewChanged(projection, null)).toBe(false)
  expect(viewChanged(projection, projection)).toBe(false)
  expect(viewChanged(projection, { ...projection, eye: [0.04, 0, 1] })).toBe(
    true,
  )
  expect(
    viewChanged(projection, {
      ...projection,
      rays: projection.rays.toReversed(),
    }),
  ).toBe(true)
})
it('uses the correct planes for an oblique camera and raised rail', () => {
  // Image axes rotated toward the far side of the worktable. The pivot
  // and rail point pairs project at different scales and image heights.
  const { pivotX, pivotZ } = projection
  const c = 0.6,
    s = 0.8
  const eye = [pivotX, -0.8, 0.6]
  const project = (x: number, y: number, z: number) => {
    const dy = y - eye[1],
      dz = z - eye[2],
      depth = dy * s - dz * c
    return { x: 0.5 + (x - eye[0]) / depth, y: 0.5 - (c * dy + s * dz) / depth }
  }
  const p = project(pivotX, 0, pivotZ)
  const ahead = project(pivotX + 0.24, 0, context.floor)
  const rail = [
    project(pivotX - 0.05, 0.18, -0.04),
    project(pivotX - 0.05, -0.18, -0.04),
  ]
  const tilted = {
    ...context,
    projection: {
      ...projection,
      eye,
      rays: [
        [1, 0, -0.5],
        [0, -c, s + c / 2],
        [0, -s, -c + s / 2],
      ],
    },
  }
  for (const result of [
    estimateBase(tilted, [p, ahead], false),
    estimateBase(tilted, [p, ...rail], true),
  ]) {
    if (!result || 'error' in result) throw Error()
    expect(result.workspace.forward).toBeCloseTo(0)
    expect(result.workspace.right).toBeCloseTo(150)
    expect(result.workspace.yaw).toBeCloseTo(0)
    expect(result.arrow.x).toBeCloseTo(project(pivotX + 0.085, 0, pivotZ).x)
  }
})
it('rotates the marker and previews the new forward direction with the base above the table', () => {
  const table = estimateBase(context, [pivot, { x: 0.5, y: 0.3 }], false)
  expect(table).toMatchObject({
    workspace: { forward: -150, right: 38.8, yaw: -90 },
  })
  const rail = estimateBase(context, [pivot, ...edge], true)
  expect(rail).toEqual(table)
  if (!rail || 'error' in rail) throw Error()
  expect(rail.arrow.x).toBeCloseTo(0.5)
  expect(rail.arrow.y).toBeCloseTo(0.5 - 0.085 / 0.9376)
  expect(estimateBase(context, [pivot, ...edge], true, true)).toMatchObject({
    workspace: { forward: 150, right: -38.8, yaw: 90 },
  })
})
it('retains home offsets for an already aligned parked rail and an angled marker', () => {
  const ws = { ...workspace, yaw: 35, travel: 75, forward: 45 }
  const current = {
    ...context,
    workspace: ws,
    projection: { ...projection, eye: [projection.pivotX, 0, 1] },
  }
  const points = [pivot, { x: 0.22, y: 0.25 }, { x: 0.22, y: 0.75 }]
  expect(estimateBase(current, points, true)).toMatchObject({ workspace: ws })
})
it('rejects short baselines and unregistered views', () => {
  expect(estimateBase(context, [pivot, ...edge], false)).not.toHaveProperty(
    'error',
  )
  expect(estimateBase(context, [pivot, pivot], false)).toHaveProperty('error')
  expect(estimateBase(context, [pivot, pivot], true)).toBeNull()
  expect(
    estimateBase({ ...context, projection: null }, [pivot, ...edge], true),
  ).toHaveProperty('error')
})
it('keeps a full edge trace within the controller message limit and image bounds', () => {
  const outline = outlinePixels(Array(120).fill({ x: 0.9999999, y: 0.123456 }))
  expect(outline[0]).toEqual([0.9999, 0.1235])
  expect(
    JSON.stringify({
      action: 'pick',
      target: 'block',
      revision: 12345,
      outline,
    }).length,
  ).toBeLessThan(4096)
})
