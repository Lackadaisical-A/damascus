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
import './stack.css'

type Route = Preview & {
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
  const [mask, setMask] = useState(true)
  const [preview, show] = useState<Route>()
  const [live, setLive] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const request = useRef<AbortController | null>(null)
  const running = s.phase === 'transfer'
  const player = usePlayer(
    preview,
    preview?.transferId ?? 'example-' + preview?.revision,
    running,
  )
  const showPath = preview && !running && !live
  const carrying = running && view.carryMode
  const liveRing = carrying ? view.carriedRing : view.ring ?? view.liftedRing ?? view.lastRing
  const heightMm = (point: number[]) => Math.round((point[2] - s.floor) * 1000)
  const ringStatus = carrying
    ? view.carriedRing
      ? 'Gripper estimate · ~' + heightMm(view.carriedRing) + ' mm above table'
      : 'Waiting for joint readings'
    : view.liftedRing
      ? 'Lifted · ~' + heightMm(view.liftedRing) + ' mm above table'
      : view.lastRing
        ? 'Last seen · ' + (view.ringAgeMs ?? 0) + ' ms ago'
        : undefined
  const locked = !online || !s.changeable || busy || running
  const stale = preview && !running && preview.revision !== s.revision
  const changeHeight = Number(height) !== view.riseMm
  const reviewed = !!preview?.transferId && !changeHeight && !stale
  useEffect(() => () => request.current?.abort(), [])
  async function check(example: boolean) {
    if (locked) return
    const c = new AbortController()
    request.current = c
    setBusy(true)
    show(undefined)
    setLive(false)
    setError('')
    try {
      const r = await fetch('/api/stack/check?example=' + example, {
        method: 'POST',
        signal: c.signal,
      })
      const body = await r.json()
      if (!r.ok)
        throw Error(body.detail || 'Check the camera and reconnect the arm.')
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
  return (
    <main className="stackPage">
      <div className="topline">
        <div>
          <div className="kicker">
            <span /> PAUL STACK · CAD ROUTE
          </div>
          <h1>Ring on peg</h1>
        </div>
        <button
          className="again"
          disabled={locked}
          onClick={() => send('pick', { target: 'standard' })}
        >
          <ArrowLeft /> Teaching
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
                <button aria-pressed={!mask} onClick={() => setMask(false)}>
                  RGB
                </button>
                <button aria-pressed={mask} onClick={() => setMask(true)}>
                  Guides
                </button>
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
          </div>
          <div className="stackFits">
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
          </div>
        </section>
        <section className="panel stackTwin">
          <div className="bar">
            <h2>
              <Box />{' '}
              {running
                ? 'Measured arm'
                : showPath && preview.example
                  ? 'Example route'
                  : showPath
                    ? 'Checked path'
                    : 'Live layout'}
            </h2>
            <div className="tabs">
              {preview && !running && (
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
              ring={showPath ? (player.scene?.ring ?? preview.ring) : liveRing}
              support={showPath ? preview.ring : view.ring}
              peg={showPath ? preview.peg : view.peg}
              prediction={showPath ? preview : null}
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
          {showPath ? (
            <Timeline player={player} taught />
          ) : (
            <div className="stackLegend">
              Ø28 mm opening · Ø16 mm shaft · 6 mm radial clearance
            </div>
          )}
        </section>
      </div>
      <section className="panel stackRun">
        <div>
          <h2>
            <Crosshair /> Center the fixed tip
          </h2>
          <p>
            The fixed tip enters the hole. Only the outer finger closes.
            {preview
              ? ` Leave ${preview.slideMm} mm for the ring to slide toward the arm.`
              : ' Leave room for the ring to slide toward the arm.'}
            {' '}After a confirmed miss, Studio can recheck the center and try once more.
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
                  show(undefined)
                  setError('')
                  send('pick', { target: 'stack', height: Number(height) })
                }}
              >
                Apply
              </button>
            )}
            <small>0 for the table, 20–40 for a raised support</small>
          </div>
          <p className={ready ? 'stackGood' : 'stackWarn'} role="status">
            {running
              ? s.message
              : !online
                ? 'Console disconnected.'
                : changeHeight
                  ? 'Apply the support height before checking.'
                  : issue ||
                    (ready
                      ? 'Ring and peg stable. Check the path with the arm resting high and clear.'
                      : 'Checking the ring and peg…')}
          </p>
        </div>
        <div className="stackActions">
          {s.arm ? (
            <div className="flex gap-3">
              <button
                className="again"
                disabled={locked}
                onClick={() => check(true)}
              >
                Preview example
              </button>
              <button
                className="primary"
                disabled={locked || !ready}
                onClick={() => check(false)}
              >
                {busy ? <LoaderCircle /> : <Scan />} Check real path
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
          {preview?.example && (
            <p>
              Example only · Uses the dashed positions and a raised start. It
              cannot move the arm.
            </p>
          )}
          {preview?.insertionMm && !running && !stale && (
            <p>
              Planned insertion · Fixed {preview.insertionMm[0]} mm · Moving {preview.insertionMm[1]} mm
              {preview.surfaceMm > 0 && ` · Local surface +${preview.surfaceMm} mm`}
              {preview.riseFirst && ' · Empty jaws rise first'}
            </p>
          )}
          {reviewed && preview?.transferId && (!live || running) && (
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
          {!running && !reviewed &&
            (error || notice || stale ||
              (!preview && !busy && ['stopped', 'error'].includes(s.phase))) && (
              <p className="stackWarn" role="status">
                {error || notice || s.message}
              </p>
            )}
          {!running && !reviewed && (
            <p>
              Center the ring on gold and the stand on mint. Keep the paper
              marker visible. Start high with empty jaws. A missed lift can start with a checked vertical rise.
            </p>
          )}
        </div>
      </section>
    </main>
  )
}
