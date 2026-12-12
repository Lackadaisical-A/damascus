import { useState } from 'react'
import {
  Check,
  Circle,
  CornerDownRight,
  FileDown,
  MousePointer2,
  ScanLine,
  Smartphone,
  FileText,
  Expand,
  Crosshair,
  Lasso,
} from 'lucide-react'
import {
  IPHONE_12_PRO,
  markerRight,
  type Snapshot,
  type SurveyKind,
  type Workspace,
} from './config'
type Props = {
  s: Snapshot
  enabled: boolean
  apply: (measurements: Workspace) => void
  sample: (target: string) => void
  survey: (kind: SurveyKind) => void
}

export default function Calibration({
  s,
  enabled,
  apply,
  sample,
  survey,
}: Props) {
  const [phone, setPhone] = useState(s.workspace.screen_mm > 0)
  const [values, set] = useState({
    height: String(s.workspace.height),
    forward: String(s.workspace.forward),
    right: String(s.workspace.right),
    travel: String(s.workspace.travel ?? 0),
    yaw: String(s.workspace.yaw ?? 0),
    marker_mm: phone ? String(s.workspace.marker_mm) : '',
    screen_mm: phone ? String(s.workspace.screen_mm) : '',
  })
  const measurements: Workspace = {
    height: Number(values.height),
    forward: Number(values.forward),
    right: Number(values.right),
    travel: Number(values.travel),
    yaw: Number(values.yaw),
    marker_mm: phone ? Number(values.marker_mm) : 80,
    screen_mm: phone ? Number(values.screen_mm) : 0,
  }
  const effective = markerRight(measurements)
  const invalid = Math.abs(effective) > 1000
  const missing = phone && (!values.marker_mm || !values.screen_mm)
  const changed = (Object.keys(measurements) as (keyof Workspace)[]).some(
    (k) => measurements[k] !== s.workspace[k],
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
          aria-label={
            label + (name === 'yaw' ? ' in degrees' : ' in millimeters')
          }
          value={values[name]}
          required
          onChange={(e) => set({ ...values, [name]: e.target.value })}
        />
        <small>{name === 'yaw' ? '°' : 'mm'}</small>
      </div>
    </label>
  )
  return (
    <div className="calibration">
      <div className="fit">
        <div>
          <i
            className={
              'dot ' + (s.registered && !changed ? 'green' : 'pendingDot')
            }
          />
          {changed
            ? 'Measurements pending'
            : s.registered
              ? 'Table detected'
              : 'Alignment pending'}
        </div>
        <p>
          {changed
            ? 'Save the measurements to check alignment in Mask.'
            : s.alignment || 'Waiting for the Orbbec Gemini 2.'}
        </p>
        {s.registered && !changed && (
          <small>
            {s.planeRms} mm depth fit · {s.viewAngle}° from overhead
          </small>
        )}
      </div>
      <div className="markerSource" role="group" aria-label="Marker source">
        <button
          type="button"
          aria-pressed={!phone}
          onClick={() => setPhone(false)}
        >
          <FileText /> Paper · 80 mm
        </button>
        <button
          type="button"
          aria-pressed={phone}
          onClick={() => setPhone(true)}
        >
          <Smartphone /> Phone
        </button>
      </div>
      {!phone && (
        <>
          <p>
            Park the slider. Tape marker 0 flat on the same surface as the block
            and tray. Point its +X arrow forward or use Align base.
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
        </>
      )}
      <form
        className={phone ? 'survey phoneSetup' : 'survey'}
        onSubmit={(e) => {
          e.preventDefault()
          if (enabled && !invalid && !missing) apply(measurements)
        }}
      >
        {phone && (
          <section className="scanCard">
            <div className="kicker">Scan with your phone</div>
            <a
              href="/phone-scan.png"
              target="_blank"
              rel="noreferrer"
              aria-label="Enlarge phone QR"
            >
              <img
                src="/phone-scan.png"
                width="327"
                height="327"
                alt="Scan to open PAUL marker 0"
              />
              <small>
                <Expand /> Enlarge QR
              </small>
            </a>
            <p>
              Opens the marker in Itty Bitty. Your camera feed and controls stay
              local.
            </p>
            <a href="/phone-marker.png" download="PAUL-marker.png">
              <FileDown /> Save offline marker
            </a>
          </section>
        )}
        <div>
          {phone && (
            <section className="phoneMeasure">
              <div className="kicker">Phone marker · ID 0</div>
              <button
                type="button"
                className="phonePreset"
                onClick={() => set({ ...values, ...IPHONE_12_PRO })}
              >
                <Smartphone /> Use iPhone 12 Pro estimate
              </button>
              <p>
                Use portrait at normal zoom. Measure one outer black edge and
                the table-to-glass height. Adjust for a case or camera bump.
              </p>
              <div className="measurements">
                {input('marker_mm', 'Black square', 25, 120)}
                {input('screen_mm', 'Screen height', 0.01, 50)}
              </div>
              <small>
                Park the slider. Keep the phone flat outside the arm’s path, the
                screen awake and the table clear around it.
              </small>
            </section>
          )}
          <div className="kicker">Table & marker</div>
          <p>
            Measure down from the underside of the SO-101 base to the table.
            Align base can fill in the marker offsets. For manual entry, measure
            from the pivot at rail home to the marker center. Back and left are
            negative.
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
          <details className="railSettings">
            <summary>
              Marker angle <span>{measurements.yaw}°</span>
            </summary>
            <p>
              Use 0° if the marker’s +X points straight ahead from the base.
              Positive angles turn left.
            </p>
            <div className="measurements">
              {input('yaw', 'Angle', -180, 180)}
              <button
                type="button"
                onClick={() => set({ ...values, yaw: '0' })}
              >
                Use 0°
              </button>
            </div>
          </details>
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
            disabled={!enabled || invalid || missing}
          >
            <ScanLine />
            {changed ? 'Save & calibrate' : 'Calibrate workspace'}
          </button>
          <small>
            {!enabled
              ? 'Stop the current action to calibrate.'
              : 'Rechecks the table in Mask view and clears the take. No arm movement.'}
          </small>
        </div>
      </form>
      <div className="kicker">Base alignment</div>
      <p>
        The pivot is the center of the bottom turning joint. +X points straight
        ahead from the fixed base, even when the arm turns.
      </p>
      <button
        className="option"
        disabled={!enabled || changed || !s.projection}
        onClick={() => survey('base')}
      >
        <Crosshair /> Align base
      </button>
      {changed && (
        <small>Save measurements before marking the base or objects.</small>
      )}
      <div className="kicker">Object detection</div>
      <small>
        {s.manualTargets
          ? 'Check Mask before teaching. The part should appear orange and the tray blue.'
          : 'Auto looks for an orange part and a cyan tray. Outline both items to teach PAUL your colors.'}
      </small>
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
                    ? s.targetIssues?.[label] || 'Not detected'
                    : s.reach?.[i] === false
                      ? 'Vertical pose out of reach'
                      : s.reach?.[i]
                        ? 'Vertical pose in range'
                        : 'Detected'}
              </small>
            </span>
            <button
              disabled={!s.camera || !enabled || changed}
              aria-label={'Select ' + label.toLowerCase() + ' in RGB'}
              onClick={() => sample(label.toLowerCase())}
            >
              <MousePointer2 />
              Select
            </button>
            <button
              disabled={!s.camera || !enabled || changed}
              aria-label={'Outline ' + label.toLowerCase()}
              onClick={() => survey(i ? 'tray' : 'block')}
            >
              <Lasso />
              Outline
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
