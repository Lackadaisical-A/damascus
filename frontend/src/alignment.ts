import { Matrix3, Vector3 } from 'three'
import type { Point, Projection, Snapshot, Workspace } from './config'

type Result =
  { workspace: Workspace; arrow: Point; pivot?: Point } | { error: string }
type Context = Pick<Snapshot, 'projection' | 'workspace' | 'floor'>

// Express a measured joint in the camera's current reference frame. Preview a
// proposed base transform without saving it or changing the measured angles.
export function projectArm(
  projection: Projection,
  workspace: Workspace,
  draft: Workspace,
  joints: Vector3[],
): Point[] {
  const { eye, rays, pivotX } = projection
  const camera = new Vector3().fromArray(eye)
  const inverse = new Matrix3().fromArray(rays.flat()).transpose().invert()
  const marker = (w: Workspace) =>
    new Vector3(pivotX + w.forward / 1000, (w.travel - w.right) / 1000, 0)
  const yaw = ((workspace.yaw - draft.yaw) * Math.PI) / 180
  const result: Point[] = []
  for (const joint of joints) {
    const pixel = joint
      .clone()
      .sub(marker(draft))
      .applyAxisAngle(new Vector3(0, 0, 1), yaw)
      .add(marker(workspace))
      .sub(camera)
      .applyMatrix3(inverse)
    if (!(pixel.z > 0.05)) return []
    result.push({ x: pixel.x / pixel.z, y: pixel.y / pixel.z })
  }
  return result
}

// Hold a draft during a momentary marker dropout, but never offer to
// save it if the camera came back in a different frame.
export function viewChanged(
  before: Projection | null,
  after: Projection | null,
) {
  if (!before || !after) return false
  const moved = (a: number[], b: number[]) =>
    Math.hypot(...a.map((v, i) => v - b[i]))
  return (
    moved(before.eye, after.eye) > 0.035 ||
    moved(before.rays.flat(), after.rays.flat()) > 0.095
  )
}

// Points are normalized to the actual RGB frame, excluding letterboxing.
// All intersections are evaluated in the same, as-yet uncorrected base frame.
export function estimateBase(
  { projection, workspace, floor }: Context,
  points: Point[],
  rail: boolean,
  flip = false,
): Result | null {
  if (!projection) return { error: 'Wait for table alignment.' }
  if (points.length < (rail ? 3 : 2)) return null
  const { eye, rays, pivotX, pivotZ } = projection
  const matrix = new Matrix3().fromArray(rays.flat()).transpose()
  const camera = new Vector3().fromArray(eye)
  const hit = ({ x, y }: Point, z: number) => {
    const ray = new Vector3(x, y, 1).applyMatrix3(matrix)
    const t = (z - camera.z) / ray.z
    return t > 0.05 && t < 3 ? ray.multiplyScalar(t).add(camera) : null
  }
  const pivot = hit(points[0], pivotZ)
  // Any two parallel, horizontal planes give the same direction for a
  // line on the rail. The height of the rail edge need not be measured.
  const a = rail ? hit(points[1], pivotZ) : pivot
  const b = rail ? hit(points[2], pivotZ) : hit(points[1], floor)
  if (!pivot || !a || !b)
    return { error: 'Check that all points are visible from above.' }
  const dx = b.x - a.x,
    dy = b.y - a.y
  if (Math.hypot(dx, dy) < 0.1)
    return {
      error: rail
        ? 'Choose points farther apart on the same rail edge.'
        : 'Choose a point at least 10 cm ahead of the pivot.',
    }
  const angle =
    Math.atan2(dy, dx) + (rail ? Math.PI / 2 : 0) + (flip ? Math.PI : 0)
  const c = Math.cos(angle),
    s = Math.sin(angle)
  const mx = workspace.forward / 1000 + pivotX - pivot.x
  const my = (workspace.travel - workspace.right) / 1000 - pivot.y
  const round = (v: number) => Math.round(v * 10) / 10
  const forward = round(1000 * (mx * c + my * s))
  const right = round(workspace.travel - 1000 * (-mx * s + my * c))
  const yaw = round(
    (((workspace.yaw ?? 0) - (angle * 180) / Math.PI + 900) % 360) - 180,
  )
  if (
    ![forward, right, right - workspace.travel].every(
      (v) => Math.abs(v) <= 1000,
    )
  )
    return {
      error: 'Marker offset is out of range. Recheck the pivot and base drop.',
    }
  // Preview the same 85 mm horizontal arrow that Mask will reproject.
  const end = pivot
    .clone()
    .add(new Vector3(0.085 * c, 0.085 * s, 0))
    .sub(camera)
    .applyMatrix3(matrix.invert())
  if (!(end.z > 0.05)) return { error: 'Check the pivot and camera angle.' }
  return {
    workspace: { ...workspace, forward, right, yaw },
    arrow: { x: end.x / end.z, y: end.y / end.z },
  }
}

export function outlinePixels(points: Point[]) {
  // Four decimal places keep 120 vertices below the controller message limit.
  const unit = (v: number) => Math.min(0.9999, Number(v.toFixed(4)))
  return points.map(({ x, y }) => [unit(x), unit(y)])
}

// Only direction uses pixels. Both measurements start at the parked pivot.
export function measuredBase(
  context: Context,
  forward: string,
  sideways: string,
  unit: 'in' | 'mm',
  edge: Point[],
  flip: boolean,
): Result | null {
  const { workspace: w, projection: p } = context
  if (!p) return null
  if (!forward.trim() || !sideways.trim())
    return { error: 'Enter both measurements from the parked pivot.' }
  const mm = (value: string) =>
    Math.round(Number(value) * (unit === 'in' ? 25.4 : 1) * 100) / 100
  const x = mm(forward),
    offset = mm(sideways)
  const right = Math.round((offset + w.travel) * 100) / 100
  if (
    ![x, right, offset].every((v) => Number.isFinite(v) && Math.abs(v) <= 1000)
  )
    return { error: 'Check the units. Offsets must be within one metre.' }
  const pivot = new Vector3(p.pivotX, 0, p.pivotZ)
  let yaw = w.yaw
  if (edge.length === 1) return null
  if (edge.length === 2) {
    const [anchor] = projectArm(p, w, w, [pivot])
    if (!anchor) return { error: 'Check the camera angle.' }
    const result = estimateBase(context, [anchor, ...edge], true)
    if (!result || 'error' in result) return result
    yaw = result.workspace.yaw
    // Both click orders describe the same rail. Keep the nearest heading.
    if (Math.cos(((yaw - w.yaw) * Math.PI) / 180) < 0) yaw += 180
  }
  yaw = Math.round((((yaw + (flip ? 180 : 0) + 900) % 360) - 180) * 10) / 10
  const workspace = { ...w, forward: x, right, yaw }
  const [origin, arrow] = projectArm(p, w, workspace, [
    pivot,
    pivot.clone().add(new Vector3(0.085, 0, 0)),
  ])
  if (
    !origin ||
    !arrow ||
    [origin, arrow].some((v) => v.x < 0 || v.x > 1 || v.y < 0 || v.y > 1)
  )
    return {
      error: 'The base projects outside the camera. Check both offsets and +X.',
    }
  return { workspace, arrow, pivot: origin }
}
