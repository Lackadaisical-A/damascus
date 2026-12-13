import { useEffect, useRef, useState } from 'react'
import {
  ArrowLeft,
  Box,
  Crosshair,
  LoaderCircle,
  Scan,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import type { Preview, Snapshot } from './config'
import Scene from './Scene'
import LiveFeed from './LiveFeed'
import Timeline from './Timeline'
import TransferRun from './TransferRun'
import { usePlayer } from './usePreview'
import { cameraNotice, reviewStatus } from './ringStatus'
import { placementMarks, placementTargets, placementZones, ringStarts, spacingMm, type RingStart } from './ringPlacement'
import './stack.css'

type Route = Preview & {
  requestedAt?: number
  demoIds: string[]
  forecasts?: (Preview & { label: string; selected: number })[]
  cadMesh?: boolean
  revision: number
  example: boolean
  slideMm: number
  insertionMm: [number, number]
  surfaceMm: number
  riseFirst: boolean
}
type Props = {
  s: Snapshot
  online: boolean
  send: (action: string, extra?: object) => void
}

export default function StackPanel({ s, online, send }: Props) {
  const view = s.stack!
  const [height, setHeight] = useState(String(view.riseMm))
  const [zoom, setZoom] = useState(true)
  const [closeup, setCloseup] = useState(true)
  const [cameraMode, setCameraMode] = useState<'rgb' | 'mask' | 'place'>('mask')
  const [start, setStart] = useState<RingStart | 'Free'>('Free')
  const [preview, show] = useState<Route>()
  const [checkedPath, rememberPath] = useState<Route>()
  const [expired, setExpired] = useState(false)
  const [generation, advance] = useState(0)
  const [source, setSource] = useState(-1)
  const [live, setLive] = useState(false)
  const [busy, setBusy] = useState(false)
  const [review, setReview] = useState(false)
  const [excluded, exclude] = useState<string[]>([])
  const demos = s.ringDemos ?? []
  const selection = demos.filter(d => !d.issue && !excluded.includes(d.id))
  const idle = ['idle', 'stopped', 'error'].includes(s.phase)
  const placing = idle && cameraMode === 'place'
  const mask = cameraMode !== 'rgb' && !placing
  const marks = placing && online ? placementMarks(s, view, start) : []
  const zones = placing && online && start === 'Free' ? placementZones(s, view.riseMm) : []
  const spacing = start === 'Free' ? spacingMm(view) : placementTargets(start).span
  const primary = idle
    ? s.ringSlot ? 'Set up demo ' + s.ringSlot : ''
    : s.phase === 'ready'
      ? 'Recenter & follow'
      : s.phase === 'range_ready'
        ? 'Capture pose'
        : s.phase === 'teaching' ? 'Save demo ' + s.ringSlot : ''
  const [error, setError] = useState('')
  const request = useRef<AbortController | null>(null)
  const running = s.phase === 'transfer'
  const reviewing = running || (review && idle)
  const raw = preview?.forecasts?.[source]
  const active = raw ?? preview
  const player = usePlayer(
    active,
    (preview?.transferId ?? 'prediction-' + generation) + '/' + source,
    running,
  )
  const showPath = preview && reviewing && !running && !live
  const carrying = running && view.carryMode
  const liveRing = carrying ? view.carriedRing : view.trackedRing ?? view.ring ?? view.liftedRing ?? view.lastRing
  const heightMm = (point: number[]) => Math.round((point[2] - s.floor) * 1000)
  const ringStatus = carrying
    ? view.carriedRing
      ? 'Gripper estimate · ~' + heightMm(view.carriedRing) + ' mm above table'
      : 'Waiting for joint readings'
    : view.trackedRing
      ? (view.rimDepth ? 'CAD + depth · ' + view.rimDepth.points + ' points' : view.rimOutline ? 'CAD + outline · ' + view.rimOutline.points + ' edges' : 'Grip estimate') + ' · ~' + heightMm(view.trackedRing) + ' mm'
    : view.liftedRing
      ? 'Lifted · ~' + heightMm(view.liftedRing) + ' mm above table'
      : view.lastRing
        ? 'Last seen · ' + (view.ringAgeMs ?? 0) + ' ms ago'
        : undefined
  const locked = !online || !s.changeable || busy || running
  const stale = preview && !running && (preview.revision !== s.revision ||
    preview.demoIds?.join() !== selection.map(d => d.id).join())
  const changeHeight = Number(height) !== view.riseMm
  const samePath = !!checkedPath && checkedPath.revision === s.revision &&
    checkedPath.demoIds.join() === selection.map(d => d.id).join()
  const reviewed = !!preview?.transferId && !changeHeight && !stale && (!expired || running)
  const canReturn = samePath && !expired && !changeHeight && preview?.example
  function clearPreview() {
    show(undefined)
    rememberPath(undefined)
    setError('')
    setExpired(false)
  }
  useEffect(() => () => request.current?.abort(), [])
  async function check(example: boolean) {
    if (locked) return
    const c = new AbortController()
    request.current = c
    setBusy(true)
    const requestedAt = performance.now()
    setError('')
    try {
      const query = new URLSearchParams({ example: String(example), demos: selection.map(d => d.id).join(',') })
      const r = await fetch('/api/stack/check?' + query, {
        method: 'POST',
        signal: c.signal,
      })
      const body = await r.json()
      if (!r.ok)
        throw Error(body.detail || 'Check the camera and reconnect the arm.')
      if (c.signal.aborted) return
      if (!example) {
        rememberPath({ ...body, requestedAt })
        setExpired(false)
      }
      setSource(-1)
      setLive(false)
      advance(n => n + 1)
      show(body)
    } catch (e) {
      if (!c.signal.aborted)
        setError(e instanceof Error ? e.message : 'Could not check route.')
    } finally {
      if (!c.signal.aborted) setBusy(false)
    }
  }
  const notice =
    s.arm && s.notice?.startsWith('Connecting to the SO-101') ? '' : s.notice
  const issue = view.issues.join(' ')
  const ready = s.stableTargets && s.registered && !issue && !changeHeight
  const [warning, warn] = useState('')
  useEffect(() => {
    if (!checkedPath) return
    const deadline = (checkedPath.requestedAt ?? performance.now()) + 85_000
    const timer = window.setTimeout(() => setExpired(true), Math.max(0, deadline - performance.now()))
    return () => window.clearTimeout(timer)
  }, [checkedPath])
  // Smooth text only. Motion always uses current sensor readings.
  useEffect(() => {
    if (!issue || running) { warn(''); return }
    const timer = window.setTimeout(() => warn(issue), 650)
    return () => window.clearTimeout(timer)
  }, [issue, running])
  const camera = cameraNotice(issue, warning)
  const expiredView = expired && !!preview?.transferId && !running
  const status = reviewStatus({
    running, message: s.message, online, changeHeight, busy, camera,
    expired: expiredView, stale: !!stale, reviewed, model: !!preview?.example,
  })
  return (
    <main className="stackPage">
      <div className="topline">
        <div>
          <div className="kicker">
            <span /> PAUL · INSTANT POLICY
          </div>
          <h1>Ring on peg</h1>
        </div>
        <button
          className="again"
          disabled={locked || !idle}
          onClick={() => send('pick', { target: 'standard' })}
        >
          <ArrowLeft /> Other tasks
        </button>
      </div>
      <div className="stackGrid">
        <section className="panel stackCamera">
          <div className="bar">
            <h2>
              <Scan /> Workspace
            </h2>
            <div className="flex items-center gap-2">
              <div className="tabs">
                <button aria-pressed={cameraMode === 'rgb'} onClick={() => setCameraMode('rgb')}>
                  RGB
                </button>
                <button aria-pressed={mask} onClick={() => setCameraMode('mask')}>
                  Guides
                </button>
                {idle && <button aria-pressed={placing} onClick={() => setCameraMode('place')}>
                  Place
                </button>}
              </div>
              <button
                className="icon"
                aria-label={zoom ? 'Show full camera' : 'Zoom camera'}
                onClick={() => setZoom(!zoom)}
              >
                {zoom ? <ZoomOut /> : <ZoomIn />}
              </button>
            </div>
          </div>
          <div className={'picture stackFeed' + (zoom ? ' cropped' : '')}>
            <LiveFeed
              mode={mask ? 'mask' : 'rgb'}
              alt="Ring and peg on the worktable"
            />
            {(marks.length > 0 || zones.length > 0) && (
              <svg className="placeMarks" viewBox="0 0 1280 720" aria-hidden="true">
                {zones.map(({ part, outline }) => (
                  <polygon key={part} points={outline} stroke={part === 'ring' ? '#ffcb52' : '#64ffca'}
                    strokeWidth="2" strokeDasharray="6 5" fill="none" />
                ))}
                {marks.map(m => (
                  <g key={m.part} stroke={m.part === 'ring' ? '#ffcb52' : '#64ffca'}>
                    <polygon points={m.outline} fill="none" strokeDasharray={start === 'Free' ? undefined : '7 4'} />
                    <path d={`M${m.x - 6} ${m.y}h12 M${m.x} ${m.y - 6}v12`} />
                  </g>
                ))}
              </svg>
            )}
          </div>
          {placing ? (
            <div className="placeOptions">
              <div className="tabs" role="group" aria-label="Ring starting position">
                {(['Free', ...Object.keys(ringStarts)] as (RingStart | 'Free')[]).map(name => (
                  <button key={name} aria-pressed={name === start} disabled={busy} onClick={() => {
                    if (name === start) return
                    setStart(name)
                    clearPreview()
                  }}>{name}</button>
                ))}
              </div>
              <span>{spacing == null ? 'Waiting for both parts' : spacing + (start === 'Free' ? ' mm apart' : ' mm target')}</span>
              <div className="placeOffsets">
                {zones.length ? (
                  <span>Keep <b>ring</b> and <b>peg</b> centers inside their colors, at least 118 mm apart.</span>
                ) : marks.length === 2 ? marks.map(m => (
                  <span key={m.part}>
                    <b>{m.part === 'ring' ? 'Ring' : 'Peg'}</b>
                    {m.offset === undefined ? 'Searching' : m.offset + ' mm from guide'}
                  </span>
                )) : !online ? 'Console disconnected.' : 'Uncover the marker and its entire white border.'}
              </div>
            </div>
          ) : <div className="stackFits">
            {(['ring', 'peg'] as const).map((part, i) => (
              <div key={part}>
                <b>{i ? 'Peg' : 'Ring'}</b>
                <span>
                  {!i && ringStatus ? (
                    <span className={view.lastRing ? 'stackWarn' : 'liftHeight'}>
                      {ringStatus}
                    </span>
                  ) : view[part]
                    ? view[(part + 'Fit') as 'ringFit' | 'pegFit'] +
                      (i && view.pegEdges
                        ? '% base edge · '
                        : !i && view.ringEdges
                          ? '% rim edges · '
                          : '% outline · ') +
                      view[(part + 'RangeMm') as 'ringRangeMm' | 'pegRangeMm'] +
                      ' mm from pivot'
                    : 'Searching'}
                </span>
              </div>
            ))}
          </div>}
        </section>
        <section className="panel stackTwin">
          <div className="bar">
            <h2>
              <Box />{' '}
              {running
                ? 'Measured arm'
                : showPath && (preview.example || raw)
                  ? 'Instant Policy'
                  : showPath
                    ? 'Hybrid path'
                    : 'Live layout'}
            </h2>
            <div className="tabs">
              {preview && reviewing && !running && (
                <button aria-pressed={live} onClick={() => setLive(!live)}>
                  {live ? 'Show path' : 'Show live'}
                </button>
              )}
              <button aria-pressed={!closeup} onClick={() => setCloseup(false)}>
                Arm
              </button>
              <button aria-pressed={closeup} onClick={() => setCloseup(true)}>
                Grip
              </button>
            </div>
          </div>
          <div className="armScene">
            <Scene
              twin
              reset={0}
              closeup={closeup}
              floor={s.floor}
              workspace={s.workspace}
              pose={showPath ? (player.scene?.pose ?? s.pose) : s.pose}
              ring={showPath ? (player.scene?.ring ?? active?.ring) : liveRing}
              support={showPath ? preview.ring : view.ring}
              peg={showPath ? preview.peg : view.peg}
              prediction={showPath ? active : null}
              cursor={showPath ? player.scene?.index : undefined}
            />
            {!showPath && ringStatus && (
              <div className="hud topLeft">{ringStatus}</div>
            )}
            {showPath && (
              <div className="hud topLeft">
                {player.scene?.frame?.label ?? 'Start'}
              </div>
            )}
          </div>
          {showPath && preview.forecasts && (
            <div className="tabs ringTracks" aria-label="Prediction view">
              <button aria-pressed={!raw} onClick={() => setSource(-1)}>Hybrid path</button>
              {preview.forecasts.map((p, i) => (
                <button key={p.label} aria-pressed={source === i} onClick={() => setSource(i)}>
                  {['Lower', 'Pinch', 'Carry', 'Release'][i]}
                </button>
              ))}
            </div>
          )}
          {showPath ? (
            <Timeline player={player} taught />
          ) : (
            <div className="stackLegend">
              {view.cadMesh ? 'PAUL Stack · 3MF' : 'Stack profiles'} · Ø28 mm bore · Ø16 mm peg
            </div>
          )}
        </section>
      </div>
      {!running && (
        <section className="panel ringTeacher">
          <div className="demoHeader">
            <h2>PAUL demonstrations</h2>
            <span>{selection.length} of 4 selected</span>
          </div>
          <div className="demoSlots">
            {[1, 2, 3, 4].map(slot => {
              const take = demos.find(d => d.slot === slot)
              const checked = !!take && selection.includes(take)
              return (
                <div key={slot} data-current={!reviewing && slot === s.ringSlot}>
                  <button disabled={!idle || locked} onClick={() => {
                    setReview(false)
                    clearPreview()
                    send('ring_slot', {target: slot})
                  }}>
                    <strong>Demo {slot}</strong>
                    <small>{take ? take.seconds + ' s · ' + (take.issue ? 'Check take' : 'Saved') : 'Empty'}</small>
                  </button>
                  {take && !take.issue && (
                    <input type="checkbox" aria-label={'Use demo ' + slot}
                      checked={checked} disabled={locked || !idle}
                      onChange={() => {
                        clearPreview()
                        exclude(checked ? [...excluded, take.id] : excluded.filter(id => id !== take.id))
                      }} />
                  )}
                </div>
              )
            })}
          </div>
          {!reviewing && (
            <>
              <p role="status" className={s.notice || s.phase === 'error' ? 'stackWarn' : ''}>
                {s.notice || (idle && !s.ringSlot && demos.length === 4
                  ? 'All four takes saved. Select the demos to use, then choose Instant Policy.'
                  : idle && !s.message.startsWith('Demo ') && s.phase !== 'error'
                  ? view.teachingReady
                    ? 'Ready to teach. Open the jaws, pinch the rim, place the ring, then open and lift clear.'
                    : 'Show the ring and peg together. Leave the hole visible until setup finishes.'
                  : s.message)}
                {s.phase === 'teaching' && ' · ' + s.elapsed.toFixed(1) + ' s · ' + s.ringCount + ' samples'}
                {s.remaining > 0 && ' · ' + Math.ceil(s.remaining) + ' s'}
              </p>
              <div className="demoHeader">
                <button className="primary" disabled={!primary || !online || !!s.voice || (idle && !s.changeable)}
                  onClick={() => send('ring_button')}>
                  {primary || (idle ? 'Choose a slot to redo' : s.phase === 'aligning' ? 'Aligning…' : 'Preparing…')}
                </button>
                <small>Single press on PAUL does the same</small>
              </div>
            </>
          )}
          <button className="again" disabled={locked || !idle || (!reviewing && !selection.length)}
            onClick={() => {
              clearPreview()
              setReview(!reviewing)
              setError('')
              if (!reviewing && ready && s.arm && s.policy) void check(false)
              if (reviewing && s.ringSlot) send('ring_slot', {target: s.ringSlot})
            }}>
            {reviewing ? 'Back to recording' : 'Use selected demos with Instant Policy'}
          </button>
        </section>
      )}
      {reviewing && <section className="panel stackRun">
        <div>
          <h2>
            <Crosshair /> Center the fixed tip
          </h2>
          <p>
            The fixed tip enters the hole. Only the outer finger closes.
            {preview
              && !preview.example ? ` Leave ${preview.slideMm} mm for the ring to slide toward the arm.`
              : ' Leave room for the ring to slide toward the arm.'}
            {' '}After closing, PAUL monitors jaw load and tracks the peg.
            Click Run once to start the whole sequence. Pause or Esc holds the arm.
          </p>
          <div className="stackHeight">
            <label>
              Ring support{' '}
              <input
                type="number"
                min="0"
                max="40"
                step="0.1"
                value={height}
                disabled={locked}
                onChange={(e) => setHeight(e.target.value)}
              />{' '}
              mm
            </label>
            {changeHeight && (
              <button
                disabled={
                  locked ||
                  !height ||
                  !Number.isFinite(Number(height)) ||
                  Number(height) < 0 ||
                  Number(height) > 40
                }
                onClick={() => {
                  clearPreview()
                  setError('')
                  send('pick', { target: 'stack', height: Number(height) })
                }}
              >
                Apply
              </button>
            )}
            <small>0 for the table, 20–40 for a raised support</small>
          </div>
          <p className={'ringStatus ' + (status.warn ? 'stackWarn' : 'stackGood')} role="status">
            {status.text}
          </p>
        </div>
        <div className="stackActions">
          {s.arm ? (
            <div className="flex gap-3">
              <button
                className="again"
                disabled={locked || !selection.length}
                onClick={() => check(true)}
              >
                Predict in 3D
              </button>
              <button
                className="primary"
                disabled={locked || !s.registered || changeHeight || !selection.length}
                onClick={() => check(false)}
              >
                {busy ? <LoaderCircle /> : <Scan />} {reviewed || expiredView ? 'Refresh path' : 'Check real path'}
              </button>
            </div>
          ) : (
            <button
              className="again"
              disabled={locked}
              onClick={() => send('scan_connect')}
            >
              Connect SO-101
            </button>
          )}
          {canReturn && (
            <button className="again" disabled={locked} onClick={() => {
              show(checkedPath)
              setError('')
              setSource(-1)
              setLive(false)
            }}>Return to hybrid path</button>
          )}
          {preview && !running && !stale && (
            <p role="status">
              <strong>{preview.example || raw ? 'Instant Policy only' : 'Instant Policy + geometry'} · Demos {preview.demoIds?.map(id => id.split('-')[0]).join(', ')}</strong>
              <br />
              {preview.example
                ? `${preview.queries} queries from the first selected demo’s approach · ${preview.reason}. Preview only.`
                : raw
                  ? `Raw ${raw.label} prediction · Target ${raw.selected+1} selected. Orange points exceed the arm’s reach. Return to Hybrid path to run.`
                  : 'Instant Policy steers descent and carry and requests close and release. Geometry sets the pickup and placement poses. The animation assumes a successful grip.'}
            </p>
          )}
          {preview?.insertionMm && !running && !stale && (
            <p>
              Planned insertion · Fixed {preview.insertionMm[0]} mm · Moving {preview.insertionMm[1]} mm
              {preview.surfaceMm > 0 && ` · Local surface +${preview.surfaceMm} mm`}
              {preview.riseFirst && ' · Empty jaws rise first'}
            </p>
          )}
          {reviewed && preview?.transferId && ((!live && !raw && !busy) || running) && (
            <div className="realPath">
              <TransferRun
                key={preview.transferId}
                station={s}
                online={online}
                revision={preview.revision}
                send={send}
                token={preview.transferId}
                stack
                feedback={false}
                gap={preview.clearanceMm}
              />
            </div>
          )}
          {!running && (error || (!reviewed &&
            (notice || stale ||
              (!preview && !busy && ['stopped', 'error'].includes(s.phase))))) && (
              <p className="stackWarn" role="status">
                {error || notice || s.message}
              </p>
            )}
          {!running && !reviewed && (
            <p>
              {placing && start !== 'Free'
                ? 'Gold marks the suggested ring start. Keep the stand on mint. Check the real path after moving either part.'
                : 'Move either part before checking. Use the same demos and check the real path for the new positions.'}
              {' '}Keep the marker visible. Start high with empty jaws.
            </p>
          )}
        </div>
      </section>}
    </main>
  )
}
