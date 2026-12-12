import { useState } from 'react'
import {
  Check,
  Circle,
  CornerDownRight,
  FileDown,
  MousePointer2,
  ScanLine,
} from 'lucide-react'
import { markerRight, type Snapshot, type Workspace } from './config'
type Props = {
  s: Snapshot
  enabled: boolean
  apply: (measurements: Workspace) => void
  sample: (target: string) => void
}

export default function Calibration({ s, enabled, apply, sample }: Props) {
  const [values, set] = useState({
    height: String(s.workspace.height),
    forward: String(s.workspace.forward),
    right: String(s.workspace.right),
    travel: String(s.workspace.travel ?? 0),
  })
  const effective = markerRight({
    right: Number(values.right),
    travel: Number(values.travel),
  })
  const invalid = Math.abs(effective) > 1000
  const changed = (Object.keys(values) as (keyof Workspace)[]).some(
    (k) => !values[k].trim() || Number(values[k]) !== s.workspace[k],
  )
  const input = (
    name: keyof Workspace,
    label: string,
    min = -1000,
    max = 1000,
  ) => (
    <label>
      {label}
      <div>
        <input
          type="number"
          step="0.01"
          min={min}
          max={max}
          aria-label={label + ' in millimeters'}
          value={values[name]}
          required
          onChange={(e) => set({ ...values, [name]: e.target.value })}
        />
        <small>mm</small>
      </div>
    </label>
  )
  return (
    <div className="calibration">
      <div className="fit">
        <div>
          <i className={'dot ' + (s.registered ? 'green' : 'pendingDot')} />
          {s.registered ? 'Table aligned' : 'Alignment pending'}
        </div>
        <p>{s.alignment || 'Waiting for the Orbbec Gemini 2.'}</p>
        {s.registered && (
          <small>
            {s.planeRms} mm depth fit · {s.viewAngle}° from overhead
          </small>
        )}
      </div>
      <p>
        Keep the slider stationary. Tape marker 0 flat on the same surface as
        the block and tray. Point its +X arrow forward from the arm.
      </p>
      <a
        className="option"
        href="/table-marker.pdf"
        target="_blank"
        rel="noreferrer"
      >
        <FileDown />
        Print 80 mm marker at actual size
      </a>
      <form
        className="survey"
        onSubmit={(e) => {
          e.preventDefault()
          if (enabled)
            apply({
              height: Number(values.height),
              forward: Number(values.forward),
              right: Number(values.right),
              travel: Number(values.travel),
            })
        }}
      >
        <div className="kicker">Table & marker</div>
        <p>
          Measure the drop from the underside of the SO-101 base. At your marked
          home position, measure from the shoulder pivot to the marker center.
          Use negative values for back or left.
        </p>
        <div className="measurements">
          {input('height', 'Base drop', -300, 600)}
          {input('forward', 'Forward')}
          {input('right', 'Right')}
        </div>
        <small>
          <CornerDownRight />
          {(Number(values.height) / 25.4).toFixed(2)} in drop · Keep the table
          parallel to the base
        </small>
        <details className="railSettings" open={s.workspace.travel !== 0}>
          <summary>
            LeSlider position <span>{Number(values.travel) || 0} mm</span>
          </summary>
          <p>
            Mark one home position on the fixed rail. For a side-to-side rail,
            enter the parked carriage’s distance from home. Right is positive,
            left is negative. Keep the carriage still throughout each take.
          </p>
          <div className="measurements">
            {input('travel', 'From home')}
            <button
              type="button"
              onClick={() => set({ ...values, travel: '0' })}
            >
              Use 0 mm
            </button>
          </div>
          <small role="status">
            {invalid
              ? 'Effective offset must be within ±1000 mm.'
              : !values.travel || !values.right
                ? 'Enter both distances.'
                : 'Marker center · ' +
                  Math.abs(Number(effective.toFixed(2))) +
                  ' mm ' +
                  (effective < 0 ? 'left' : 'right') +
                  ' of the current pivot'}
          </small>
          <small>
            Manual measurement only. This does not move or track the rail.
          </small>
        </details>
        <button
          type="submit"
          className="primary"
          disabled={!enabled || invalid}
        >
          <ScanLine />
          {changed ? 'Save & calibrate' : 'Calibrate workspace'}
        </button>
        <small>
          {!enabled
            ? 'Stop the current action to calibrate.'
            : 'Rechecks the table in Mask view and clears the take. No arm movement.'}
        </small>
      </form>
      <div className="kicker">Object detection</div>
      {['Block', 'Tray'].map((label, i) => {
        const found = s.registered && s.labels.includes(label)
        return (
          <div className="target" key={label}>
            {found ? <Check /> : <Circle />}
            <span>
              {label}
              <small>
                {!s.registered
                  ? 'Awaiting alignment'
                  : !found
                    ? 'Not detected'
                    : s.reach?.[i] === false
                      ? 'Vertical pose out of reach'
                      : s.reach?.[i]
                        ? 'Vertical pose in range'
                        : 'Detected'}
              </small>
            </span>
            <button
              disabled={!s.camera || !enabled}
              onClick={() => sample(label.toLowerCase())}
            >
              <MousePointer2 />
              Sample color
            </button>
          </div>
        )
      })}
      <small>
        Reach estimates use the arm model. Check the pivot overlay and
        clearances before following.
      </small>
    </div>
  )
}
