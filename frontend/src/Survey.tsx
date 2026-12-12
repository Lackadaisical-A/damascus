import { useState, type PointerEvent } from 'react'
import {
  Check,
  Crosshair,
  Lasso,
  Repeat2,
  RefreshCw,
  RotateCcw,
  Undo2,
  X,
} from 'lucide-react'
import { estimateBase, outlinePixels, viewChanged } from './alignment'
import LiveFeed from './LiveFeed'
import {
  objectPixel,
  type Point,
  type Snapshot,
  type SurveyKind,
} from './config'

type Props = {
  s: Snapshot
  kind: SurveyKind
  close: () => void
  apply: (action: 'workspace' | 'pick', data: object) => void
}
const px = (p: Point) => p.x * 1280
const py = (p: Point) => p.y * 720

export default function Survey({ s, kind, close, apply }: Props) {
  const [points, setPoints] = useState<Point[]>([])
  const [rail, setRail] = useState(true)
  const [flip, setFlip] = useState(false)
  const [loaded, ready] = useState(false)
  const [refresh, setRefresh] = useState(0)
  const [reference, setReference] = useState(s.projection)
  const base = kind === 'base'
  const n = points.length
  const limit = base ? (rail ? 3 : 2) : 120
  const title = base ? 'Align base' : 'Outline ' + kind
  const shifted = n > 0 && viewChanged(reference, s.projection)
  const result = base && !shifted ? estimateBase(s, points, rail, flip) : null
  const preview = result && 'workspace' in result ? result : null
  const area = base
    ? 0
    : Math.abs(
        points.reduce((v, p, i) => {
          const next = points[(i + 1) % n]
          return v + px(p) * py(next) - px(next) * py(p)
        }, 0),
      ) / 2
  const valid =
    s.camera && loaded && !shifted && (base ? !!preview : n >= 3 && area >= 60)
  const instructions = shifted
    ? 'Camera or marker moved. Clear these points and start again.'
    : base && !s.projection
      ? 'Waiting for the table marker. Keep all four corners visible. Your points are still here.'
      : !base
        ? n === limit
          ? 'Point limit reached. Review or undo the last point.'
          : n >= 3 && area < 60
            ? 'Enclose a larger area inside the object edge.'
            : 'Click around the ' +
              kind +
              ' or drag along its edge. Keep the background outside. The last point connects to the first.'
        : result && 'error' in result
          ? result.error
          : preview
            ? 'Check the +X arrow. It should point straight ahead from the fixed base toward the work area.'
            : !n
              ? 'Click the center of the lowest rotating joint, where the arm turns left and right.'
              : !rail
                ? 'Click the bare worktable straight ahead of the pivot, at least 10 cm away.'
                : n === 1
                  ? 'Click one end of a straight rail edge. Use only a rail that runs side to side across the base.'
                  : 'Click far along that same edge at the same height. Avoid the brackets.'
  const add = (e: PointerEvent<HTMLDivElement>, drag: boolean) => {
    if (
      !loaded ||
      !s.camera ||
      shifted ||
      (base && !s.projection) ||
      !e.isPrimary ||
      (e.button !== 0 && !drag)
    )
      return
    const img = e.currentTarget
    const p = objectPixel(
      img.getBoundingClientRect(),
      e.clientX,
      e.clientY,
      1280,
      720,
    )
    if (!p) return
    if (!n) setReference(s.projection)
    if (!drag) img.setPointerCapture(e.pointerId)
    setPoints((prev) => {
      if (prev.length >= limit) return prev
      const last = prev.at(-1)
      if (
        last &&
        Math.hypot(px(last) - px(p), py(last) - py(p)) < (drag ? 12 : 2)
      )
        return prev
      return [...prev, p]
    })
    setFlip(false)
  }
  const clear = () => {
    setFlip(false)
    setPoints([])
  }
  const submit = () => {
    if (!valid) return
    if (preview) apply('workspace', preview.workspace)
    else if (!base)
      apply('pick', { target: kind, outline: outlinePixels(points) })
  }
  return (
    <section
      className={'tracer trace-' + kind}
      role="dialog"
      aria-label={title}
      aria-modal="true"
    >
      <div className="traceBar">
        <h2>
          {base ? <Crosshair /> : <Lasso />}
          {title}
        </h2>
        {base && (
          <div className="tabs" role="group" aria-label="Forward reference">
            <button
              aria-pressed={rail}
              onClick={() => {
                setRail(true)
                clear()
              }}
            >
              LeSlider edge
            </button>
            <button
              aria-pressed={!rail}
              onClick={() => {
                setRail(false)
                clear()
              }}
            >
              Table point
            </button>
          </div>
        )}
        <button
          className="refreshFeed"
          onClick={() => {
            ready(false)
            setRefresh((n) => n + 1)
          }}
          aria-label="Refresh camera feed"
          title="Refresh camera feed"
        >
          <RefreshCw />
          Refresh feed
        </button>
        <button className="icon" aria-label="Cancel drawing" onClick={close}>
          <X />
        </button>
      </div>
      <div className="traceHelp" role="status">
        <b>
          {base
            ? preview
              ? 'Review'
              : Math.min(n + 1, limit) + ' / ' + limit
            : n + (n === 1 ? ' point' : ' points')}
        </b>
        <span>{instructions}</span>
      </div>
      <div
        className="traceImage"
        onPointerDown={(e) => add(e, false)}
        onPointerMove={(e) => {
          if (
            !base &&
            e.buttons & 1 &&
            e.currentTarget.hasPointerCapture(e.pointerId)
          )
            add(e, true)
        }}
      >
        <LiveFeed
          key={refresh}
          mode="rgb"
          alt="Live Orbbec RGB for calibration"
          draggable={false}
          onLive={ready}
        />
        <svg viewBox="0 0 1280 720" aria-hidden="true">
          {base && n === 3 && (
            <line
              x1={px(points[1])}
              y1={py(points[1])}
              x2={px(points[2])}
              y2={py(points[2])}
              strokeDasharray="7 4"
            />
          )}
          {preview && (
            <g
              className="traceArrow"
              transform={
                'translate(' + px(points[0]) + ' ' + py(points[0]) + ')'
              }
            >
              <g
                transform={
                  'rotate(' +
                  (Math.atan2(
                    py(preview.arrow) - py(points[0]),
                    px(preview.arrow) - px(points[0]),
                  ) *
                    180) /
                    Math.PI +
                  ')'
                }
              >
                <line
                  x2={Math.hypot(
                    px(preview.arrow) - px(points[0]),
                    py(preview.arrow) - py(points[0]),
                  )}
                />
                <path
                  transform={
                    'translate(' +
                    Math.hypot(
                      px(preview.arrow) - px(points[0]),
                      py(preview.arrow) - py(points[0]),
                    ) +
                    ' 0)'
                  }
                  d="M-13 -7 L0 0 L-13 7"
                  fill="none"
                />
              </g>
              <text
                x={px(preview.arrow) - px(points[0]) + 5}
                y={py(preview.arrow) - py(points[0]) - 6}
              >
                +X
              </text>
            </g>
          )}
          {!base && !!n && (
            <polygon
              points={points.map((p) => px(p) + ',' + py(p)).join(' ')}
              fill="currentColor"
              fillOpacity=".16"
            />
          )}
          {points.map((p, i) => (
            <g key={i} transform={'translate(' + px(p) + ' ' + py(p) + ')'}>
              <circle
                r={base ? 7 : i === 0 ? 5 : 3}
                fill="currentColor"
                stroke="#18111e"
              />
              {base && (
                <text x="10" y="-12">
                  {i === 0 ? 'Pivot' : !rail ? 'Ahead' : i === 1 ? 'A' : 'B'}
                </text>
              )}
            </g>
          ))}
        </svg>
      </div>
      <div className="traceReadout">
        {preview ? (
          <>
            <span>
              Forward <b>{preview.workspace.forward} mm</b>
            </span>
            <span>
              Right <b>{preview.workspace.right} mm</b>
            </span>
            <span>
              Marker angle <b>{preview.workspace.yaw}°</b>
            </span>
            {rail && (
              <button onClick={() => setFlip(!flip)}>
                <Repeat2 /> Flip +X
              </button>
            )}
          </>
        ) : base ? (
          'Keep the camera, marker and slider fixed. Use Table point if the rail is angled or hidden.'
        ) : kind === 'block' ? (
          'PAUL learns the part’s color and size here. Leave the gripper and background outside the outline.'
        ) : (
          'Keep the tray still and separate from the part while selecting it.'
        )}
      </div>
      <div className="traceBar traceActions">
        <button
          onClick={() => {
            setPoints(points.slice(0, -1))
            setFlip(false)
          }}
          disabled={!n}
        >
          <Undo2 /> Undo
        </button>
        <button onClick={clear} disabled={!n}>
          <RotateCcw /> Clear
        </button>
        {preview && (
          <small>
            Saving rechecks alignment and clears the current take. No arm
            motion.
          </small>
        )}
        <button onClick={close}>Cancel</button>
        <button className="traceApply" disabled={!valid} onClick={submit}>
          <Check />
          {base ? 'Save base' : 'Use outline'}
        </button>
      </div>
    </section>
  )
}
