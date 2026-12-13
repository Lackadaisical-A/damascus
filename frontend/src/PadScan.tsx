import { useEffect, useRef, useState } from 'react'
import { Move3D, Check, Square, X, Radar } from 'lucide-react'
import type { Snapshot } from './config'
import LiveFeed from './LiveFeed'
import './padScan.css'

type Props = {
  s: Snapshot
  online: boolean
  send: (action: string, extra?: object) => void
  close: () => void
}

export default function PadScan({ s, online, send, close }: Props) {
  const scan = s.scan
  const pickup = scan?.pickup ?? s.modelFit
  const count = scan?.poses?.length ?? (pickup ? 18 : 13)
  const [confirmed, confirm] = useState<number | null>(null)
  const [submitted, submit] = useState(false)
  const sending = useRef(send)
  const [live, ready] = useState(false)
  const active = s.phase === 'pad_scan'
  const checked = confirmed === s.revision && online && live
  const path = scan?.path ?? []
  const guide = scan?.guide
  const route = path.map((p) => p.join(',')).join(' ')
  const current = scan?.index ?? 0
  const observations = scan?.observations ?? []
  const report = scan?.report
  const prepared = scan?.state === 'ready'
  const fitting = scan?.state === 'fitting'
  const probe = prepared ? scan?.probe : undefined
  const checkedPose = scan?.checks?.at(-1)
  const comparisons = probe ? [probe] : (scan?.checks ?? [])
  const lastIndex = comparisons.findLastIndex((m) => m.gapMm != null)
  const lastMatch = comparisons[lastIndex]
  const [selected, select] = useState<number | null>(null)
  const reviewing = !!report || scan?.state === 'rejected'
  const highlight = reviewing && selected !== null ? selected : lastIndex
  const issue = scan?.startIssue
  const canCheck =
    online && s.camera && s.registered && !s.locked && s.arm && live && !s.voice
  const digits = (value: number) => Math.round(value * 10) / 10
  useEffect(() => {
    sending.current = send
  }, [send])
  useEffect(() => {
    if (!online || !live || !prepared) confirm(null)
  }, [online, live, prepared])
  useEffect(() => {
    if (!active) return
    const watch = () => {
      if (!online || !live || document.hidden) sending.current('stop')
      else sending.current('scan_watch')
    }
    watch()
    const interval = window.setInterval(watch, 180)
    document.addEventListener('visibilitychange', watch)
    return () => {
      window.clearInterval(interval)
      document.removeEventListener('visibilitychange', watch)
    }
  }, [active, online, live])
  const info = !online
    ? 'Controller disconnected. Check the arm.'
    : !live
      ? 'Waiting for live camera video.'
      : !active && s.notice?.startsWith('Start with the gripper')
        ? issue
          ? 'Raise the gripper and face forward. See the joint readings above.'
          : 'Start angles in range. Hold still, then check the path again.'
        : s.notice ||
          (active ||
          report ||
          scan?.state === 'rejected' ||
          s.phase === 'error' ||
          s.phase === 'stopped'
            ? s.message
            : s.locked
              ? 'Replace the marker and unlock alignment first.'
              : !s.arm
                ? 'Connect for measurements. This step leaves motor power unchanged.'
                : !s.registered
                  ? 'Show all four marker corners and wait for table alignment.'
                  : prepared
                    ? 'Path checked. The gripper closes first.'
                    : 'Keep the arm at rest with the gripper raised. Check the path before enabling motor power.')
  const plan = () => {
    select(null)
    confirm(null)
    submit(false)
    send('scan_plan')
  }
  return (
    <section
      className="tracer poseScan"
      role="dialog"
      aria-modal="true"
      aria-label="Multi-pose calibration"
    >
      <div className="traceBar">
        <h2>
          <Move3D /> Multi-pose calibration
        </h2>
        <span className="scanBadge">
          {active
            ? 'POWERED ROUTINE'
            : report
              ? 'CHECK RESULTS'
              : 'SO-101 · REAL'}
        </span>
        {!active && (
          <button
            className="icon"
            aria-label="Close calibration"
            onClick={close}
          >
            <X />
          </button>
        )}
      </div>
      <div className="scanGrid">
        <div className="scanFeed">
          <LiveFeed
            mode="rgb"
            alt="Live Orbbec for pose calibration"
            onLive={ready}
            draggable={false}
          />
          {(!!path.length || !!scan?.reused) && (
            <svg
              viewBox="0 0 1280 720"
              aria-label="Planned stops, encoder predictions and measured fingertips"
            >
              <polyline
                points={route}
                fill="none"
                stroke="#291c34"
                strokeOpacity=".75"
                strokeWidth="5"
              />
              <polyline
                points={route}
                stroke="#dfb7ff"
                strokeDasharray="6 7"
                fill="none"
                strokeWidth="2"
              />
              {path.map(([x, y], i) => (
                <circle
                  key={i}
                  cx={x}
                  cy={y}
                  r={active && i === current ? 13 : 7}
                  fill={active && i === current ? '#ffcd65' : '#dfb7ff'}
                  stroke="#18121e"
                  strokeWidth="3.5"
                />
              ))}
              {comparisons.map(({ point, projected, estimated, gapMm }, i) => {
                if (!point || !projected) return null
                const [x, y] = projected
                const [u, v] = point
                return (
                  <g
                    key={i}
                    opacity={
                      i === highlight ? 1 : selected !== null ? 0.24 : 0.55
                    }
                  >
                    <title>{gapMm} mm</title>
                    {estimated && (
                      <circle
                        cx={estimated[0]}
                        cy={estimated[1]}
                        r="5"
                        fill="#dfb7ff"
                        stroke="#291c34"
                        strokeWidth="2"
                      />
                    )}
                    <line
                      x1={x}
                      y1={y}
                      x2={u}
                      y2={v}
                      stroke="#ffe0a0"
                      strokeWidth="2.5"
                    />
                    <path
                      d={`M${x - 11} ${y}h22 M${x} ${y - 11}v22`}
                      stroke="#ffcd65"
                      strokeWidth="4"
                    />
                    <circle
                      cx={u}
                      cy={v}
                      r="10"
                      fill="none"
                      stroke="#53f1c6"
                      strokeWidth="4"
                    />
                  </g>
                )
              })}
            </svg>
          )}
          {scan?.state === 'countdown' && (
            <strong>{Math.ceil(s.remaining)}</strong>
          )}
          <div className="scanLegend">
            {scan?.reused
              ? 'Saved scan  ·  Gold + model before fit    Mint ○ camera'
              : path.length
                ? `Plum · ${guide ? 'adjusted' : 'route'}    Gold + model    Mint ○ camera`
                : 'RGB  /  1280 × 720'}
          </div>
        </div>
        <div className="scanDetails">
          <div className="kicker">
            {report || fitting
              ? scan?.reused
                ? 'Saved scan'
                : 'Validation'
              : active
                ? 'Automatic scan'
                : 'Route preview'}
          </div>
          <h3>
            {fitting
              ? 'Checking each pose…'
              : report
                ? 'Proposed alignment'
                : active
                  ? scan?.state === 'countdown'
                    ? 'Stand clear'
                    : scan?.state === 'closing'
                      ? 'Closing empty gripper'
                      : scan?.poses?.[current]?.name
                  : scan?.state === 'rejected'
                    ? 'No change saved'
                    : prepared
                      ? 'Path checked'
                      : issue
                        ? 'Adjust starting pose'
                        : count + ' tabletop stops'}
          </h3>
          {pickup && !active && !fitting && !report && !scan?.table && (
            <p>
              {count} stops include five above the pickup area. Pickup low
              checks the fit independently. The error must be under 5 mm.
            </p>
          )}
          {scan?.previousReport && (
            <div className="padNote" role="status">
              <b>Previous scan · {scan.accepted} of {count} matches</b>
              <span>The latest camera view differed. The previous scan matches the current view and arm calibration.</span>
            </div>
          )}
          {scan?.table && (
            <div className="scanGuide">
              <b>Table depth · {scan.table.tiles} patches</b>
              <span>{scan.table.pickupTiles} near pickup · {scan.table.pickupRmsMm} mm RMS</span>
            </div>
          )}
          {report?.pickupMm != null && (
            <div className="padNote success">
              <b>Pickup low · {report.pickupBeforeMm} → {report.pickupMm} mm</b>
              <span>Independent check · {report.pickupCount} other pickup stops used</span>
              {report.routeMarginMm != null && (
                <span>Next scan · {report.routeMarginMm} mm modeled clearance</span>
              )}
            </div>
          )}
          {report?.reachTrim && (
            <div className="padNote">
              <b>Correction across the sweep</b>
              <span>At pickup · Pan {digits(report.reachTrim[0])}° · Lift {digits(report.reachTrim[1])}°</span>
              <span>The correction tapers toward the other end of the table. Elbow and wrist offsets stay fixed.</span>
              <small>Fixed fit rejected · {report.fixedLimit}</small>
            </div>
          )}
          {!!report?.excluded?.length && (
            <div className="padNote warning">Excluded from fit · {report.excluded.join(', ')}</div>
          )}
          {guide && !report && (
            <div className="scanGuide" role="status">
              <b>
                {guide.previous ? 'Previous scan' : 'Auto-adjusted'} ·{' '}
                {guide.distanceMm} mm
              </b>
              <span>
                Camera search · {guide.count}{' '}
                {guide.count === 1 ? 'match' : 'matches'}
              </span>
            </div>
          )}
          {report ? (
            <div className="scanStats">
              {report.beforeMm != null && (
                <>
                  <span>
                    Median 3D gap{' '}
                    <b>
                      {report.beforeMm} → {report.afterMm} mm
                    </b>
                  </span>
                  <span>
                    Held-out 3D gap <b>{report.heldMm} mm</b>
                  </span>
                  {report.worstMm != null && (
                    <span>
                      Worst held-out 3D gap <b>{report.worstMm} mm</b>
                    </span>
                  )}
                </>
              )}
              <span>
                Median gap{' '}
                <b>
                  {report.before} → {report.after} px
                </b>
              </span>
              <span>
                Held-out median <b>{report.held} px</b>
              </span>
              <span>
                Worst held-out gap <b>{report.worst} px</b>
              </span>
              <span>
                Poses used for fit <b>{report.used} / {pickup ? count - 1 : count}</b>
              </span>
              <span>
                Forward{' '}
                <b>
                  {digits(s.workspace.forward)} → {digits(report.forward)} mm
                </b>
              </span>
              <span>
                Right{' '}
                <b>
                  {digits(s.workspace.right)} → {digits(report.right)} mm
                </b>
              </span>
              <span>
                Yaw{' '}
                <b>
                  {digits(s.workspace.yaw)}° → {digits(report.yaw)}°
                </b>
              </span>
            </div>
          ) : fitting ? (
            <p>
              Each pose is checked using a fit from the other poses. No arm
              movement.
            </p>
          ) : (
            <>
              {active || scan?.state === 'rejected' ? (
                <>
                  <p>
                    {active ? 'Pose ' + (current + 1) + ' of ' + count + ' · ' : ''}
                    {scan?.accepted} of {observations.length} pad matches ·{' '}
                    {pickup ? '11 needed including Pickup low and both rolls' : '7 needed'}
                  </p>
                  <div className="scanTicks">
                    {scan?.poses?.map((p, i) => (
                      <i
                        key={p.name}
                        title={
                          p.name +
                          ' · ' +
                          (scan?.checks?.[i]?.gapMm != null
                            ? scan.checks[i].gapMm + ' mm'
                            : (scan?.checks?.[i]?.reason ?? 'Pending'))
                        }
                        aria-label={
                          p.name +
                          ' · ' +
                          (scan?.checks?.[i]?.reason ?? 'Pending')
                        }
                        className={
                          observations[i]
                            ? 'ok'
                            : observations[i] === null
                              ? 'skipped'
                              : active && current === i
                                ? 'here'
                                : ''
                        }
                      />
                    ))}
                  </div>
                  {lastMatch && (
                    <div className="padNote success">
                      <b>
                        {scan?.poses?.[lastIndex]?.name} · {lastMatch.gapMm} mm
                        gap
                      </b>
                      <span>Camera − model · {lastMatch.gapPx} px</span>
                      <span>XYZ {lastMatch.deltaMm?.join(' / ')} mm</span>
                      {lastMatch.residualMm != null && (
                        <span>
                          After adjustment · {lastMatch.residualMm} mm
                        </span>
                      )}
                    </div>
                  )}
                  {checkedPose && checkedPose.reason !== 'Confirmed' && (
                    <div className="padNote warning">
                      <b>
                        {scan?.poses?.[observations.length - 1]?.name} ·{' '}
                        {checkedPose.hits}/{checkedPose.frames} frames
                      </b>
                      {checkedPose.reason}
                    </div>
                  )}
                  <p>{info}</p>
                  {active && (
                    <p>
                      Keep this tab visible. Hold or Esc pauses motion. Stop
                      cuts torque and the arm can fall.
                    </p>
                  )}
                </>
              ) : (
                <>
                  {issue ? (
                    <div className="padNote warning" role="status">
                      <b>Raise the gripper and face forward</b>
                      {issue.split(' · ').map((value) => (
                        <span key={value}>{value}</span>
                      ))}
                    </div>
                  ) : (
                    <p>
                      The empty jaws close first. The arm crosses the white
                      table, rolls 90° and returns to center at up to 12°/s.
                    </p>
                  )}
                  {probe && (
                    <div
                      className={
                        'padNote ' +
                        (probe.point ? 'success' : probe.done ? 'warning' : '')
                      }
                      role="status"
                    >
                      <b>
                        {probe.point
                          ? `Stationary gap · ${probe.gapMm} mm`
                          : 'Stationary pad check'}
                      </b>
                      {probe.point && probe.deltaMm && (
                        <span>
                          Camera − model · XYZ {probe.deltaMm.join(' / ')} mm
                        </span>
                      )}
                      {probe.message}
                    </div>
                  )}
                  {!prepared && s.notice && !s.notice.startsWith('Start with the gripper') && (
                    <div className={s.notice.startsWith('Table checked') ? 'padNote success' : 'padNote warning'} role="status">
                      {s.notice}
                    </div>
                  )}
                  {!!scan?.clearance && (
                    <p className="scanClearance">
                      Modeled table clearance ≥ {scan.clearance} mm
                    </p>
                  )}
                  <p>
                    Clear the table except for the marker. Check cables and the
                    full sweep. Stay outside reach by the switch. No obstacle
                    detection.
                  </p>
                  {prepared && (
                    <label>
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={!canCheck}
                        onChange={(e) =>
                          confirm(e.target.checked ? s.revision : null)
                        }
                      />{' '}
                      <span>
                        Rail secured, gripper empty, sweep clear. I’m ready for
                        the jaws to close and the arm to move.
                      </span>
                    </label>
                  )}
                </>
              )}
            </>
          )}
          {report?.modelOffsets && (
            <div className="padNote success">
              <b>Proposed model offsets</b>
              <span>Lift · Elbow · Bend · Roll</span>
              <span>
                {report.modelOffsets.map((a) => digits(a) + '°').join(' / ')}
              </span>
            </div>
          )}
          {report && (
            <p>
              Apply updates the camera alignment
              {report.modelOffsets || report.reachTrim ? ' and measured poses' : ''}. It leaves the motors
              still and keeps the measured table height.
              {report.reachTrim && ' Future physical paths use the same correction in reverse.'}
              {pickup && ' Record a fresh demo for physical runs. The open fingers are checked again at pickup height before closing.'}
            </p>
          )}
          {!active && !fitting && !report && !prepared && s.arm && (
            <div className="scanReuse">
              {s.modelFit && (
                <>
                  <b>{s.workspace.pickup_fit ? 'Pickup alignment applied' : 'Joint model applied'}</b>
                  <button
                    type="button"
                    disabled={!canCheck}
                    onClick={() => send('scan_table')}
                  >
                    Check table
                  </button>
                  <small>Preview tabletop depth at rest. No motion or changes.</small>
                </>
              )}
              <button
                type="button"
                disabled={!canCheck}
                onClick={() => {
                  select(null)
                  confirm(null)
                  send('scan_refit')
                }}
              >
                Recheck saved scan
              </button>
              <small>{pickup
                ? 'Checks the latest scan, then the previous one if the view differs. No motion.'
                : 'Uses the last scan without moving the arm.'}</small>
            </div>
          )}
          {reviewing && !!scan?.checks?.length && (
            <details
              className="poseReadings"
              onToggle={(e) => {
                if (!e.currentTarget.open) select(null)
              }}
            >
              <summary>Measurements by pose</summary>
              {scan.checks.map((check, i) => (
                <button
                  key={i}
                  type="button"
                  aria-pressed={highlight === i}
                  onClick={() => select(i)}
                >
                  <span>{scan.poses?.[i]?.name}</span>
                  <b>{check.gapMm == null ? 'Skipped' : check.gapMm + ' mm'}</b>
                  {i === highlight && (
                    <small>
                      {check.deltaMm
                        ? 'XYZ ' +
                          check.deltaMm.join(' / ') +
                          ' mm · ' +
                          check.gapPx +
                          ' px' +
                          (check.residualMm != null
                            ? ' · Adjusted gap ' + check.residualMm + ' mm'
                            : '')
                        : check.reason}
                    </small>
                  )}
                </button>
              ))}
            </details>
          )}
        </div>
      </div>
      <div className="traceBar traceActions">
        <small role="status">
          {active ? 'Stay clear until the arm stops.' : info}
        </small>
        {active ? (
          <>
            <button onClick={() => send('stop')}>Hold · Esc</button>
            <button className="scanStop" onClick={() => send('stop_off')}>
              <Square fill="currentColor" /> Stop · Torque off
            </button>
          </>
        ) : (
          <>
            {s.arm && (
              <button disabled={!canCheck || fitting} onClick={plan}>
                <Radar />
                {prepared || report ? 'Recheck path' : 'Check path'}
              </button>
            )}
            {!s.arm ? (
              <button
                className="traceApply"
                disabled={!online}
                onClick={() => send('scan_connect')}
              >
                Connect arm
              </button>
            ) : report ? (
              <button
                className="traceApply"
                disabled={!canCheck}
                onClick={() => {
                  send('scan_apply')
                  close()
                }}
              >
                <Check />
                Apply alignment
              </button>
            ) : (
              <button
                className="traceApply"
                disabled={!checked || !canCheck || !prepared || submitted}
                onClick={() => {
                  submit(true)
                  send('scan_begin', { clear: true, closeJaws: true })
                }}
              >
                Close jaws & start
              </button>
            )}
          </>
        )}
      </div>
    </section>
  )
}
