import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, Check, Crosshair, RotateCcw } from 'lucide-react'
import { Matrix3, Vector3 } from 'three'
import { projectArm } from './alignment'
import type { Point, Snapshot } from './config'
import type { PadView } from './robot/pad'

export type PadStill = { image: ImageData; view: PadView }

export function padStill(
  img: HTMLImageElement,
  s: Snapshot,
  joints: Vector3[],
): PadStill | null {
  const p = s.projection
  if (!p || !img.naturalWidth || !img.naturalHeight || joints.length < 3)
    return null
  const [wrist, pad, side] = projectArm(
    p,
    s.workspace,
    s.workspace,
    joints.slice(-3),
  )
  if (!pad || pad.x < 0 || pad.x >= 1 || pad.y < 0 || pad.y >= 1) return null
  const inverse = new Matrix3().fromArray(p.rays.flat()).transpose().invert()
  const depth = joints
    .at(-2)!
    .clone()
    .sub(new Vector3().fromArray(p.eye))
    .applyMatrix3(inverse).z
  const w = img.naturalWidth,
    h = img.naturalHeight
  const pixelsPerMm =
    w / Math.hypot(...p.rays.map((row) => row[0])) / depth / 1000
  if (!(pixelsPerMm > 0 && Number.isFinite(pixelsPerMm))) return null
  // Freeze the visible RGB pixels and the projection together. The camera
  // and telemetry are separate streams, so the arm must be stationary.
  const size = Math.min(w, h, Math.max(180, Math.round(315 * pixelsPerMm)))
  const start = (x: number, max: number) =>
    Math.max(0, Math.min(max - size, Math.round(x * max - size / 2)))
  const left = start(pad.x, w),
    top = start(pad.y, h)
  const local = (p: Point) => ({ x: p.x * w - left, y: p.y * h - top })
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = size
  const ctx = canvas.getContext('2d')
  if (!ctx) return null
  ctx.drawImage(img, -left, -top)
  return {
    image: ctx.getImageData(0, 0, size, size),
    view: {
      pad: local(pad),
      wrist: local(wrist),
      side: local(side),
      pixelsPerMm,
    },
  }
}

type Props = { still: PadStill; back: () => void; close: () => void }
export default function PadCheck({ still, back, close }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [result, setResult] = useState<Point | null | 'error'>()
  const [mark, setMark] = useState<Point | null>(null)
  useEffect(() => {
    canvas.current?.getContext('2d')?.putImageData(still.image, 0, 0)
    const worker = new Worker(
      new URL('./robot/pad.worker.ts', import.meta.url),
      { type: 'module' },
    )
    worker.onmessage = ({ data }) => setResult(data)
    worker.onerror = () => setResult('error')
    worker.postMessage(still)
    return () => worker.terminate()
  }, [still])
  const size = still.image.width
  const pad = still.view.pad
  const suggestion = result && result !== 'error' ? result : null
  const target = mark ?? suggestion
  const color = mark ? '#cfabff' : '#63f3ce'
  const distance = target
    ? Math.hypot(target.x - pad.x, target.y - pad.y)
    : null
  return (
    <section
      className="tracer padCheck"
      role="dialog"
      aria-modal="true"
      aria-label="Check fixed pad"
    >
      <div className="traceBar">
        <h2>
          <Crosshair />
          Check fixed pad
        </h2>
        <span>Frozen RGB · read only</span>
      </div>
      <div className="padLayout">
        <div
          className="padPhoto"
          onClick={(e) => {
            const rect = e.currentTarget.getBoundingClientRect()
            setMark({
              x: ((e.clientX - rect.left) * size) / rect.width,
              y: ((e.clientY - rect.top) * size) / rect.height,
            })
          }}
        >
          <canvas
            ref={canvas}
            width={size}
            height={size}
            aria-label="Stationary gripper. Click the fixed finger’s contact point to compare."
          />
          <svg
            viewBox={'0 0 ' + size + ' ' + size}
            fill="none"
            aria-hidden="true"
          >
            {target && (
              <line
                x1={pad.x}
                y1={pad.y}
                x2={target.x}
                y2={target.y}
                stroke="white"
                strokeDasharray="2 2"
                strokeWidth="1"
              />
            )}
            <path
              d="M-7 0H7M0 -7V7"
              transform={'translate(' + pad.x + ' ' + pad.y + ')'}
              stroke="#ffcd65"
            />
            {target && (
              <g stroke={color}>
                <circle cx={target.x} cy={target.y} r="5" />
                <circle
                  cx={target.x}
                  cy={target.y}
                  r="0.7"
                  fill={color}
                  stroke="none"
                />
              </g>
            )}
          </svg>
        </div>
        <div className="padInfo">
          <div className="kicker">Image gap</div>
          <strong aria-live="polite">
            {distance !== null ? distance.toFixed(1) + ' px' : '—'}
          </strong>
          <div className="padKey">
            <span style={{ color: '#ffcd65' }}>+</span> Projected fixed pad
          </div>
          <div className="padKey" role="status">
            <span style={{ color }}>○</span>
            {mark
              ? 'Your mark'
              : suggestion
                ? 'Camera suggestion'
                : result === undefined
                  ? 'Finding the pad…'
                  : result === 'error'
                    ? 'Detector unavailable'
                    : 'No clear match'}
          </div>
          <h3>Where to click</h3>
          <p>
            If the ring looks right, you’re done. To mark it yourself, click the
            center of the fixed finger’s inner face about <b>6 mm back</b> from
            the rounded end. This finger stays still when the jaws open.
          </p>
          <p>
            If the fingers overlap and you can’t see the pad, skip the mark. The
            gap is in image pixels. It can’t determine a joint correction from
            one pose.
          </p>
          {mark && (
            <button onClick={() => setMark(null)}>
              <RotateCcw />
              {suggestion ? 'Restore suggestion' : 'Clear mark'}
            </button>
          )}
        </div>
      </div>
      <div className="traceBar traceActions">
        <small>Closing discards this check. Calibration stays unchanged.</small>
        <button onClick={back}>
          <ArrowLeft /> Back to alignment
        </button>
        <button className="traceApply" onClick={close}>
          <Check /> Done
        </button>
      </div>
    </section>
  )
}
