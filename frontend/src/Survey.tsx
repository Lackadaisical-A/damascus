import { useRef, useState, type PointerEvent } from 'react'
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
import {
  estimateBase,
  measuredBase,
  outlinePixels,
  projectArm,
  viewChanged,
} from './alignment'
import { armLandmarks } from './robot/so101'
import LiveFeed from './LiveFeed'
import PadCheck, { padStill, type PadStill } from './PadCheck'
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
  const [landmarks] = useState(() => (base ? armLandmarks() : null))
  const [showArm, toggleArm] = useState(true)
  const feed = useRef<HTMLDivElement>(null)
  const [still, setStill] = useState<PadStill | null>(null)
  const [checkError, setCheckError] = useState(false)
  const [measured, setMeasured] = useState(false)
  const [unit, setUnit] = useState<'mm' | 'in'>('mm')
  const [forward, setForward] = useState(String(s.workspace.forward))
  const [right, setRight] = useState(
    String(Number((s.workspace.right - s.workspace.travel).toFixed(2))),
  )
  const n = points.length
  const limit = base ? (rail && !measured ? 3 : 2) : 120
  const title = base ? 'Align base' : 'Outline ' + kind
  const shifted = n > 0 && viewChanged(reference, s.projection)
  const result =
    base && !shifted
      ? measured
        ? measuredBase(s, forward, right, unit, points, flip)
        : estimateBase(s, points, rail, flip)
      : null
  const preview = result && 'workspace' in result ? result : null
  const pivot = preview?.pivot ?? points[0]
  const edge = measured ? points : points.slice(1)
  const chain =
    landmarks &&
    showArm &&
    loaded &&
    s.arm &&
    s.registered &&
    s.projection &&
    !shifted
      ? projectArm(
          s.projection,
          s.workspace,
          preview?.workspace ?? s.workspace,
          landmarks(s.pose),
        )
      : []
  const pad = chain.at(-1)
  const canCheck =
    !!pad &&
    s.camera &&
    s.mode === 'hardware' &&
    ['idle', 'stopped'].includes(s.phase) &&
    !n &&
    !measured
  const checkPad = () => {
    const img = feed.current?.querySelector('img')
    if (!canCheck || !img || !landmarks) return
    const frame = padStill(img, s, landmarks(s.pose, true))
    setCheckError(!frame)
    if (frame) setStill(frame)
  }
  const area = base
    ? 0
    : Math.abs(
        points.reduce((v, p, i) => {
          const next = points[(i + 1) % n]
          return v + px(p) * py(next) - px(next) * py(p)
        }, 0),
      ) / 2
  const valid =
    s.camera &&
    loaded &&
    !shifted &&
    (base ? !!preview && !s.locked : n >= 3 && area >= 60)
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
          : measured
            ? n === 1
              ? 'Click far along the same straight rail edge.'
              : 'Measure from the parked pivot to the marker center. Click two points on a rail edge to update +X, or keep the saved heading.'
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
  if (still)
    return (
      <PadCheck
        still={still}
        close={close}
        back={() => {
          ready(false)
          setStill(null)
        }}
      />
    )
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
              aria-pressed={!measured && rail}
              onClick={() => {
                setMeasured(false)
                setRail(true)
                clear()
              }}
            >
              LeSlider edge
            </button>
            <button
              aria-pressed={!measured && !rail}
              onClick={() => {
                setMeasured(false)
                setRail(false)
                clear()
              }}
            >
              Table point
            </button>
            <button
              aria-pressed={measured}
              onClick={() => {
                setMeasured(true)
                setRail(true)
                clear()
              }}
            >
              Measured
            </button>
          </div>
        )}
        {base && s.arm && (
          <button aria-pressed={showArm} onClick={() => toggleArm(!showArm)}>
            {showArm ? 'Hide arm' : 'Show arm'}
          </button>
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
      {measured && (
        <div className="traceReadout measureBase">
          <label>
            Forward · perpendicular{' '}
            <input
              type="number"
              step="any"
              value={forward}
              onChange={(e) => setForward(e.target.value)}
            />
          </label>
          <label>
            Right · along rail{' '}
            <input
              type="number"
              step="any"
              value={right}
              onChange={(e) => setRight(e.target.value)}
            />
          </label>
          <div className="tabs" role="group" aria-label="Measurement units">
            {(['mm', 'in'] as const).map((u) => (
              <button
                key={u}
                aria-pressed={unit === u}
                onClick={() => {
                  if (u === unit) return
                  const convert = (v: string) =>
                    v.trim()
                      ? String(
                          Number(
                            (
                              Number(v) * (u === 'in' ? 1 / 25.4 : 25.4)
                            ).toFixed(5),
                          ),
                        )
                      : ''
                  setForward(convert(forward))
                  setRight(convert(right))
                  setUnit(u)
                }}
              >
                {u}
              </button>
            ))}
          </div>
        </div>
      )}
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
        ref={feed}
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
          {pad && (
            <g stroke="#ffcd65" fill="none">
              <polyline
                points={chain.map((p) => px(p) + ',' + py(p)).join(' ')}
                strokeDasharray="7 5"
              />
              {chain.slice(0, -1).map((p, i) => (
                <circle key={i} cx={px(p)} cy={py(p)} r={i === 0 ? 11 : 6} />
              ))}
              <g transform={'translate(' + px(pad) + ' ' + py(pad) + ')'}>
                <circle r={10} />
                <path d="M-14 0H14 M0 -14V14" />
                <text
                  x={px(pad) > 1150 ? -110 : 14}
                  y={py(pad) < 27 ? 30 : -10}
                >
                  Fixed pad
                </text>
              </g>
            </g>
          )}
          {base && rail && edge.length === 2 && (
            <line
              x1={px(edge[0])}
              y1={py(edge[0])}
              x2={px(edge[1])}
              y2={py(edge[1])}
              strokeDasharray="7 4"
            />
          )}
          {preview && (
            <g
              className="traceArrow"
              transform={'translate(' + px(pivot) + ' ' + py(pivot) + ')'}
            >
              {measured && <circle r={7} fill="currentColor" />}
              <g
                transform={
                  'rotate(' +
                  (Math.atan2(
                    py(preview.arrow) - py(pivot),
                    px(preview.arrow) - px(pivot),
                  ) *
                    180) /
                    Math.PI +
                  ')'
                }
              >
                <line
                  x2={Math.hypot(
                    px(preview.arrow) - px(pivot),
                    py(preview.arrow) - py(pivot),
                  )}
                />
                <path
                  transform={
                    'translate(' +
                    Math.hypot(
                      px(preview.arrow) - px(pivot),
                      py(preview.arrow) - py(pivot),
                    ) +
                    ' 0)'
                  }
                  d="M-13 -7 L0 0 L-13 7"
                  fill="none"
                />
              </g>
              <text
                x={px(preview.arrow) - px(pivot) + 5}
                y={py(preview.arrow) - py(pivot) - 6}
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
                  {measured
                    ? i === 0
                      ? 'A'
                      : 'B'
                    : i === 0
                      ? 'Pivot'
                      : !rail
                        ? 'Ahead'
                        : i === 1
                          ? 'A'
                          : 'B'}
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
              Right at home <b>{preview.workspace.right} mm</b>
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
          pad ? (
            canCheck ? (
              <>
                <span>
                  {checkError
                    ? 'Keep the projected pad in frame and try again.'
                    : 'Keep the arm still to compare the yellow cross with the fixed finger.'}
                </span>
                <button onClick={checkPad}>
                  <Crosshair /> Check pad
                </button>
              </>
            ) : (
              'Compare the yellow joints and fixed pad with the stationary arm. The overlay updates as you preview alignment.'
            )
          ) : (
            'Keep the camera, marker and slider fixed. Use Table point if the rail is angled or hidden.'
          )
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
            {s.locked
              ? 'Locked · Replace the marker and unlock to save changes.'
              : 'Saving rechecks alignment and clears the current take. No arm motion.'}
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
