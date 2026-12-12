import { Matrix3, Vector3 } from 'three'
import type { Point, Projection, Snapshot, Workspace } from './config'

type Result = { workspace: Workspace; arrow: Point } | { error: string }
type Context = Pick<Snapshot, 'projection' | 'workspace' | 'floor'>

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
