import { useEffect, useRef, useState, type MouseEvent } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Aperture,
  ArrowRight,
  AudioLines,
  Box,
  Camera,
  Check,
  ChevronRight,
  CircleHelp,
  Cpu,
  Focus,
  Crosshair,
  Lasso,
  LockKeyhole,
  LockKeyholeOpen,
  Glasses,
  Hand,
  LoaderCircle,
  Maximize2,
  Mic,
  Minimize2,
  Move3D,
  Library,
  RotateCcw,
  RefreshCw,
  Scan,
  SendHorizontal,
  Settings2,
  Square,
  Volume2,
  VolumeX,
  X,
  AlertCircle,
  Orbit,
  MousePointer2,
  Radio,
  QrCode,
} from 'lucide-react'
import Scene from './Scene'
import Skills from './Skills'
import Timeline, { clock } from './Timeline'
import { usePreview } from './usePreview'
import {
  type Snapshot,
  type MarkerSource,
  type HandGrip,
  markerSource,
  markerWorkspace,
  type SurveyKind,
  type Mode,
  outcome,
  START,
  modeShortcut,
  gripShortcut,
  objectPixel,
  partName,
  targetHint,
} from './config'
import Calibration, { MarkerSwitch } from './Calibration'
import Survey from './Survey'
import PadScan from './PadScan'
import LiveFeed from './LiveFeed'
import StackPanel from './StackPanel'
import './styles.css'
import './skills.css'

const stages = ['Setup', 'Calibrate', 'Teach', 'Preview']
const stageOf: Record<string, number> = {
  ready: 1,
  range_ready: 1,
  capture: 1,
  return: 1,
  countdown: 1,
  aligning: 1,
  relaxing: 1,
  teaching: 2,
  processing: 3,
  preview: 3,
}
const phaseName: Record<string, string> = {
  transfer: 'Physical transfer',
  pad_scan: 'Calibrating closed tip',
  switching: 'Switching modes',
  idle: 'Ready to teach',
  preparing: 'Checking devices',
  ready: 'Ready to calibrate',
  range_ready: 'Learn your reach',
  capture: 'Calibrating',
  return: 'Return to pose A',
  countdown: 'Starting soon',
  aligning: 'Aligning',
  relaxing: 'Checking motor release',
  teaching: 'Teaching',
  processing: 'Predicting',
  preview: 'Preview ready',
  error: 'Needs attention',
  stopped: 'On hold',
}
const actions: Record<string, [string, string]> = {
  idle: ['prepare', 'Start setup'],
  error: ['prepare', 'Retry setup'],
  stopped: ['prepare', 'Start again'],
  ready: ['confirm', 'Calibrate & follow'],
  range_ready: ['confirm', 'Capture pose'],
  teaching: ['finish', 'Finish teaching'],
  preview: ['prepare', 'New demo'],
}
const views: Mode[] = ['rgb', 'depth', 'mask']
const ranges = ['Elbow', 'Lift', 'Left', 'Right']
const rangeTitles = [
  'Bend your elbow',
  'Set your shoulder range',
  'Reach left',
  'Reach right',
]

const jawLabels: Record<HandGrip['state'], string> = {
  free: 'Jaws relaxed',
  opening: 'Opening',
  closing: 'Closing',
  open: 'Open',
  closed: 'Closed',
  paused: 'Paused',
  limited: 'Load limit',
  stalled: 'Travel stopped',
  released: 'Load high · released',
}

function RangeProgress({
  step,
  angles,
}: {
  step: number
  angles?: (number | null)[]
}) {
  return (
    <ol className="rangeSteps" aria-label="Wearable range calibration">
      {ranges.map((label, i) => (
        <li
          key={label}
          aria-current={i === step ? 'step' : undefined}
          className={i < step ? 'learned' : ''}
        >
          {i < step ? <Check aria-hidden size={12} /> : i + 1}
          {label}
          {i < step && angles?.[i] != null && <b>{angles[i]}°</b>}
        </li>
      ))}
    </ol>
  )
}
function useStation() {
  const [s, set] = useState<Snapshot>()
  const [online, connected] = useState(false)
  const socket = useRef<WebSocket | null>(null)
  useEffect(() => {
    let alive = true,
      timer = 0
    const connect = () => {
      if (!alive) return
      const ws = new WebSocket('ws://' + location.host + '/ws')
      socket.current = ws
      let received = performance.now()
      const ping = () => {
        if (performance.now() - received > 1500) {
          connected(false)
          ws.close()
          return
        }
        if (ws.readyState === 1) ws.send('{"action":"heartbeat"}')
      }
      const beat = window.setInterval(ping, 350)
      ws.onopen = ping
      ws.onmessage = (e) => {
        if (alive) {
          received = performance.now()
          set(JSON.parse(e.data))
          connected(true)
        }
      }
      ws.onclose = () => {
        window.clearInterval(beat)
        if (alive) {
          connected(false)
          timer = window.setTimeout(connect, 1300)
        }
      }
    }
    connect()
    return () => {
      alive = false
      window.clearTimeout(timer)
      socket.current?.close()
    }
  }, [])
  const send = (action: string, extra?: object) => {
    if (socket.current?.readyState === 1)
      socket.current.send(
        JSON.stringify({ action, revision: s?.revision, ...extra }),
      )
  }
  return { s, online, send }
}

function App() {
  const { s, online, send } = useStation()
  const [view, setView] = useState<Mode>('rgb')
  const [reset, home] = useState(0)
  const [expand, zoom] = useState('')
  const [dialog, open] = useState('')
  const [editSource, editMarker] = useState<MarkerSource>()
  const [text, type] = useState('')
  const [pick, choose] = useState('')
  const [refresh, setRefresh] = useState(0)
  const [drawing, setDrawing] = useState<SurveyKind | null>(null)
  const [miss, setMiss] = useState(false)
  const player = usePreview(s, dialog === 'skills')
  const {
    policy: pred,
    active,
    scene: playback,
    track,
    select,
    fraction,
    seconds,
    error: previewError,
    reload,
  } = player
  const input = useRef<HTMLInputElement>(null)
  const expanded = expand !== ''
  const simulation = s?.mode === 'simulation'
  const phase = s?.phase || 'idle'
  const index = stageOf[phase] ?? 0
  const waiting = !online || !s
  const hand = !simulation && s?.method === 'hand'
  const release = hand && phase === 'ready'
  const step =
    phase === 'capture' || phase === 'range_ready'
      ? ['c', 'd', 'e', 'f'].indexOf(s?.calibration || '')
      : -1
  const needRanges = !simulation && !hand && s && !s.rangesSaved
  const rangeButton = s?.rangesSaved ? 'Redo ranges' : 'Learn ranges'
  const [supportedRevision, support] = useState<number | null>(null)
  const supported = release && supportedRevision === s?.revision
  const main = release
    ? ['hand_begin', 'Release motors & teach']
    : phase === 'range_ready' && s?.calibration === 'recenter'
      ? ['confirm', 'Recenter']
      : phase === 'ready' && !hand && !simulation && s?.rangesSaved
        ? ['confirm', 'Recenter & follow']
        : actions[phase]
  const isVoice = !!s?.voice
  const keysActive = !!(
    hand &&
    phase === 'teaching' &&
    s?.handKeys &&
    s.handGrip &&
    online &&
    !isVoice &&
    !dialog &&
    !drawing
  )
  const handSender = useRef(send)
  useEffect(() => {
    handSender.current = send
  }, [send])
  useEffect(() => {
    if (!keysActive) return
    const cancel = () => handSender.current('hand_grip', { target: 'cancel' })
    const watch = () => {
      if (document.hidden || !document.hasFocus()) return
      handSender.current('hand_grip', { target: 'watch' })
    }
    const visibility = () => {
      if (document.hidden) cancel()
    }
    const beat = window.setInterval(watch, 100)
    window.addEventListener('blur', cancel)
    document.addEventListener('visibilitychange', visibility)
    return () => {
      window.clearInterval(beat)
      window.removeEventListener('blur', cancel)
      document.removeEventListener('visibilitychange', visibility)
      cancel()
    }
  }, [keysActive])
  const scanOpen = dialog === 'scan'
  const canRetryArm =
    !simulation && phase === 'preparing' && !s?.arm && !isVoice
  const reviewing = !!s?.previewId || !!pred
  const canChange = !!s?.changeable && online
  const calibration = (source?: MarkerSource) => {
    editMarker(source)
    open('workspace')
  }
  const changeMarker = (source: MarkerSource) => {
    if (!s || !canChange || simulation) return
    if (
      source === markerSource(s.workspace) ||
      s.samples > 0 ||
      phase === 'ready' ||
      phase === 'preparing'
    ) {
      calibration(source)
      return
    }
    send('workspace', markerWorkspace(s, source))
    choose('')
    setView('mask')
  }
  useEffect(() => {
    support(null)
  }, [phase, s?.method, online, isVoice])
  const canDraw = canChange && !simulation
  useEffect(() => {
    if (!canDraw) setDrawing(null)
  }, [canDraw])
  const survey = (kind: SurveyKind) => {
    choose('')
    open('')
    zoom('')
    setDrawing(kind)
  }
  const changeMode = (target: 'simulation' | 'hardware') => {
    if (canChange && target !== s?.mode) send('mode', { target })
  }
  useEffect(() => {
    choose('')
    open('')
    zoom('')
    setView('rgb')
    type('')
    home((value) => value + 1)
  }, [s?.mode])
  const end = (torqueOff = false) => {
    send(torqueOff ? 'stop_off' : 'stop')
    setDrawing(null)
    open('')
    zoom('')
    choose('')
  }
  useEffect(() => {
    const fn = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault()
        end()
      }
      const editing =
        !!drawing ||
        !!dialog ||
        (e.target instanceof HTMLElement &&
          !!e.target.closest(
            'input,textarea,select,[contenteditable],[role="slider"]',
          ))
      const grip = gripShortcut(
        e,
        editing || e.defaultPrevented,
        keysActive && !document.hidden,
      )
      if (grip) {
        e.preventDefault()
        send('hand_grip', { target: grip })
        return
      }
      if (
        keysActive &&
        !editing &&
        e.repeat &&
        ['ArrowUp', 'ArrowDown'].includes(e.key)
      ) {
        e.preventDefault()
        return
      }
      if (modeShortcut(e, editing || !!pick)) {
        e.preventDefault()
        changeMode(simulation ? 'hardware' : 'simulation')
      }
      if (e.key === '/' && !editing) {
        e.preventDefault()
        input.current?.focus()
      }
    }
    window.addEventListener('keydown', fn)
    return () => window.removeEventListener('keydown', fn)
  })
  const armPose = playback?.pose ?? s?.pose ?? START
  const frame = playback?.frame
  const risky = pred?.frames.filter((f) => f.reachable === false).length ?? 0
  const sceneLabel =
    track === 'taught' ? 'Taught' : track === 'policy' ? 'Policy' : 'Current'
  const trackNote =
    frame?.reachable === false
      ? 'Pose held'
      : frame?.estimated
        ? 'Estimated'
        : frame?.holding
          ? 'Carrying'
          : frame?.opened === true
            ? 'Open'
            : frame?.opened === false
              ? 'Closed'
              : ''
  const selectTarget = (name: string) => {
    choose(name === pick ? '' : name)
    setMiss(false)
    setView('rgb')
    open('')
  }
  const cameraClick = (e: MouseEvent<HTMLImageElement>) => {
    if (!pick || !canChange || view !== 'rgb') return
    const img = e.currentTarget
    const point = objectPixel(
      img.getBoundingClientRect(),
      e.clientX,
      e.clientY,
      img.naturalWidth,
      img.naturalHeight,
    )
    if (!point) {
      setMiss(true)
      return
    }
    send('pick', { target: pick, ...point })
    choose('')
    setView('mask')
  }
  const controls = s?.wearableControls
  const devices = [
    {
      name: 'Gemini 2',
      status: s?.camera,
      icon: Camera,
      info: simulation
        ? 'Simulated RGB-D'
        : s?.camera
          ? 'Orbbec · 1280 × 720'
          : s?.cameraError,
    },
    {
      name: 'SO-ARM101',
      status: s?.arm,
      icon: Move3D,
      info: s && !simulation ? s.ports[0] + ' · ' + s.armStatus : s?.armStatus,
    },
    {
      name: 'PAUL IMU',
      status: s?.wearable,
      icon: Radio,
      info: simulation
        ? 'Simulated wearable'
        : (s?.ports.slice(1).join(' + ') ?? '') +
          (controls && !hand
            ? (controls.gripper_auto_hold ? ' · Auto grip' : ' · Direct grip') +
              (controls.load_stops_enabled
                ? ` · Load stops at ${controls.max_load} arm / ${controls.gripper_max_load} gripper`
                : ' · Load stops off')
            : ''),
    },
    {
      name: 'Instant Policy',
      status: s?.policy,
      icon: Cpu,
      info: s?.policyStatus,
    },
  ]
  const maximize = (which: string) => (
    <button
      className="icon"
      aria-label={(expand === which ? 'Collapse ' : 'Expand ') + which}
      aria-expanded={expand === which}
      onClick={() => zoom(expand === which ? '' : which)}
    >
      {expand === which ? <Minimize2 /> : <Maximize2 />}
    </button>
  )
  const assistantText = waiting
    ? 'Connecting to the local controller…'
    : s.notice ||
      (s.voice === 'listening'
        ? 'Listening…'
        : s.voice
          ? 'Asking Gemini…'
          : s.message)
  return (
    <div className={'app ' + (expanded ? 'expanded' : '')}>
      <header>
        <div className="flex items-center brand">
          <img src="/symbol.svg" alt="" />
          Damascus
          <span className="divide" />
          <span className="studio">PAUL Studio</span>
        </div>
        <div className="flex items-center tools">
          <button
            className="libraryLink"
            aria-label="Saved skills"
            title="Saved skills"
            disabled={!!drawing || expanded || !canChange || scanOpen}
            onClick={() => open('skills')}
          >
            <Library />
            <span>Skills</span>
          </button>
          <div
            className="modeSwitch"
            role="group"
            aria-label="Controller mode"
            aria-keyshortcuts="m"
            title={
              canChange && !drawing
                ? 'Switch mode (M) · Clears the current take'
                : 'Stop the session before switching modes'
            }
          >
            <button
              aria-label="Simulation"
              aria-pressed={online && simulation}
              disabled={!canChange || !!drawing || scanOpen}
              onClick={() => changeMode('simulation')}
            >
              Sim
            </button>
            <button
              aria-label="Real hardware"
              aria-pressed={online && !simulation}
              disabled={!canChange || !!drawing || scanOpen}
              onClick={() => changeMode('hardware')}
            >
              <i className="dot" />
              Real
            </button>
            <kbd>M</kbd>
          </div>
          <button
            className="icon sound"
            aria-label={s?.sound ? 'Mute voice' : 'Enable voice'}
            title="Spoken instructions"
            onClick={() => send('sound')}
          >
            {s?.sound ? <Volume2 /> : <VolumeX />}
          </button>
          <button
            className="icon"
            aria-label="Settings"
            disabled={!!drawing || scanOpen}
            title="Settings"
            onClick={() => open('devices')}
          >
            <Settings2 />
          </button>
          {!simulation && s?.arm ? (
            <>
              <button
                className="holdArm"
                onClick={() => end()}
                title="Pause motion and keep the current torque state"
              >
                Hold <kbd>Esc</kbd>
              </button>
              <button
                className="stop off"
                onClick={() => end(true)}
                title="Release all six motors. The arm and anything it holds can fall."
              >
                <Square size={13} fill="currentColor" /> Stop · Torque off
              </button>
            </>
          ) : (
            <button className="stop" onClick={() => end()}>
              <Square size={13} fill="currentColor" /> Stop <kbd>Esc</kbd>
            </button>
          )}
        </div>
      </header>
      {s?.stack && !simulation ? (
        <StackPanel s={s} online={online} send={send} />
      ) : (
      <main inert={!!drawing || scanOpen}>
        <div className="topline">
          <div>
            <div className="kicker">
              <span /> DEMONSTRATION
            </div>
            <h1>{s?.bottle?.rimVisible !== undefined ? 'Bottle by rim' : s?.can ? 'Soda can' : partName(s)} to tray</h1>
          </div>
          <div className="stepper">
            {stages.map((name, i) => (
              <div
                key={name}
                className={i < index ? 'passed' : i === index ? 'current' : ''}
              >
                <b>{i < index ? <Check /> : i + 1}</b>
                {hand && i === 1 ? 'Release' : name}
              </div>
            ))}
          </div>
        </div>
        <div className={reviewing ? 'desk reviewing' : 'desk'}>
          <section
            inert={!!dialog || expand === 'arm'}
            className={
              'panel workspace ' + (expand === 'camera' ? 'large' : '')
            }
          >
            <div className="bar">
              <h2>
                <Scan />
                Workspace
              </h2>
              <div className="flex items-center gap-3">
                <div className="tabs">
                  {views.map((v, i) => (
                    <button
                      key={v}
                      onClick={() => {
                        setView(v)
                        choose('')
                      }}
                      aria-pressed={view === v}
                    >
                      {['RGB', 'Depth', 'Mask'][i]}
                    </button>
                  ))}
                </div>
                {!simulation && online && s?.camera && (
                  <button
                    className="icon"
                    aria-label="Refresh camera feed"
                    title="Refresh camera feed"
                    onClick={() => setRefresh((n) => n + 1)}
                  >
                    <RefreshCw />
                  </button>
                )}
                {maximize('camera')}
              </div>
            </div>
            <div className="picture">
              {simulation ? (
                <Scene
                  reviewing={reviewing}
                  floor={s.floor}
                  workspace={s.workspace}
                  pose={armPose}
                  block={playback?.cube ?? s.block}
                  blockYaw={s.blockYaw}
                  tray={s.tray}
                  reset={0}
                  mode={view}
                />
              ) : drawing ? null : online && s?.camera ? (
                <LiveFeed
                  key={view + pick + refresh}
                  mode={view}
                  teaching={phase === 'teaching'}
                  onClick={cameraClick}
                  alt="Local Orbbec tabletop feed"
                  className={pick ? 'picking' : ''}
                />
              ) : (
                <div className="empty">
                  <Aperture size={40} />
                  <strong>
                    {online
                      ? 'Connect the Orbbec Gemini 2'
                      : 'Waiting for the console'}
                  </strong>
                  {online && s?.cameraError}
                </div>
              )}
              {(simulation || !online || !s?.camera) && (
                <div className="hud topLeft">
                  <i className={'dot ' + (phase === 'teaching' ? 'red' : '')} />
                  {phase === 'teaching'
                    ? 'TEACHING'
                    : simulation
                      ? playback
                        ? 'SIM · ' + sceneLabel.toUpperCase()
                        : 'SIMULATED'
                      : 'OFFLINE'}
                </div>
              )}
              <div className="hud topRight">
                {clock(
                  simulation && playback ? seconds * fraction : s?.elapsed || 0,
                )}
              </div>
              {s && s.remaining > 0 && (
                <div className="countdown">{Math.ceil(s.remaining)}</div>
              )}
              <div className="feedFoot">
                <span>
                  {simulation ? <Orbit size={14} /> : <Camera size={14} />}
                  {simulation ? 'Drag to orbit' : 'Orbbec Gemini 2'}
                </span>
                <span>
                  {simulation
                    ? s.flatFallback
                      ? 'Flat fixture'
                      : s.workspace.height
                        ? s.workspace.height + ' mm drop'
                        : 'SO-101 scene'
                    : '1280 × 720'}
                </span>
              </div>
            </div>
            {s && !simulation && (
              <div className="objectStrip">
                <div className="objectButtons">
                  <button
                    className="stackEntry"
                    disabled={!s.camera || !canChange || !!s.samples || !['idle', 'stopped', 'error'].includes(s.phase)}
                    onClick={() => {
                      choose('')
                      zoom('')
                      send('pick', { target: 'stack', height: 0 })
                    }}
                  >
                    <Orbit /> Ring on peg
                  </button>
                  {(['rim', 'bottle', 'can'] as const).map((key) => {
                    const active = key === 'can' ? !!s.can : !!s.bottle && (key === 'rim') === (s.bottle.rimVisible !== undefined)
                    const found = active && s.registered && s.tracking === 'visible'
                    return (
                      <button
                        key={key}
                        type="button"
                        className="pick-block"
                        disabled={!s.camera || !canChange}
                        aria-pressed={pick === key}
                        title={key === 'rim'
                          ? 'Open bottle · click halfway down the white side in RGB'
                          : key === 'can'
                            ? 'Click the side of an upright soda can in RGB'
                            : 'Click the colored cap of an upright white bottle in RGB'}
                        onClick={() => selectTarget(key)}
                      >
                        <i className={'dot ' + (found ? 'green' : 'pendingDot')} />
                        {pick === key ? 'Cancel' : active ? 'Reselect' : 'Select'} {key}
                        {found && <Check aria-label={key === 'can' ? 'Can wall detected' : key === 'rim' ? 'Open rim and body detected' : 'Cap and wall detected'} />}
                      </button>
                    )
                  })}
                  {['Block', 'Tray'].map((name) => {
                    const found =
                      s.camera && s.registered && s.labels.includes(name) &&
                      (name !== 'Block' || partName(s) === 'Block')
                    const key = name.toLowerCase() as 'block' | 'tray'
                    return (
                      <div className="objectPair" key={name}>
                        <button
                          disabled={!s.camera || !canChange}
                          aria-pressed={pick === key}
                          onClick={() => selectTarget(key)}
                          className={'pick-' + key}
                        >
                          <i
                            className={
                              'dot ' + (found ? 'green' : 'pendingDot')
                            }
                          />
                          {pick === key ? 'Cancel' : partName(s) !== 'Block' && key === 'block' ? 'Switch to' : 'Select'} {key}
                          {found && <Check aria-label="Detected" />}
                        </button>
                        <button
                          aria-label={'Outline ' + key}
                          title={'Outline ' + key}
                          disabled={!s.camera || !canChange}
                          onClick={() => survey(key)}
                        >
                          <Lasso />
                        </button>
                      </div>
                    )
                  })}
                </div>
                <span role="status">
                  {pick
                    ? (miss ? 'Click inside the picture. ' : '') +
                      (pick === 'tray'
                        ? 'Click a solid part of the tray rim.'
                        : pick === 'rim'
                          ? 'Click halfway down the white side of the open bottle. Keep the mouth visible and jaws clear.'
                          : pick === 'bottle'
                          ? 'Click the center of the colored cap. Show the white body and keep the jaws clear.'
                          : pick === 'can'
                            ? 'Click the middle of the upright can’s side, below the shiny rim.'
                            : 'Click the middle of the block in RGB.')
                    : targetHint(s)}
                </span>
              </div>
            )}
            {s && !simulation && (
              <div className="alignmentStrip">
                <MarkerSwitch
                  compact
                  value={markerSource(s.workspace)}
                  disabled={!canChange || s.locked}
                  onChange={changeMarker}
                />
                <i
                  className={
                    'dot ' + (online && s.registered ? 'green' : 'pendingDot')
                  }
                />
                <span>
                  {s.workspace.marker_mm} mm · {s.workspace.height} mm drop
                  {s.workspace.travel
                    ? ' · Rail ' +
                      (s.workspace.travel > 0 ? '+' : '') +
                      s.workspace.travel +
                      ' mm'
                    : ''}
                </span>
                <span className="alignmentNote" role="status">
                  {waiting
                    ? 'Reconnecting…'
                    : s.locked
                      ? s.alignment
                      : s.registered
                        ? 'Table fit · ' + s.planeRms + ' mm'
                        : s.alignment || 'Waiting for camera'}
                </span>
                <button
                  disabled={!canChange || (!s.locked && !s.lockable)}
                  aria-pressed={!!s.locked}
                  title={
                    s.locked
                      ? 'Restore the marker to its measured position before unlocking.'
                      : 'Verify the stationary arm and rail before locking. Keep the camera and base fixed.'
                  }
                  onClick={() =>
                    send('reference', { target: s.locked ? 'unlock' : 'lock' })
                  }
                >
                  {s.locked ? <LockKeyhole /> : <LockKeyholeOpen />}
                  {s.locked ? 'Unlock' : 'Lock alignment'}
                </button>
                <button
                  disabled={!canChange || !s.projection}
                  onClick={() => survey('base')}
                  title="Mark the base pivot and forward direction"
                >
                  <Crosshair /> Align base
                </button>
                {s.scan && (
                  <button
                    disabled={
                      !canChange ||
                      !['idle', 'stopped', 'error'].includes(phase) ||
                      !!s.samples
                    }
                    title="Check camera alignment using a supervised motorized scan"
                    onClick={() => {
                      choose('')
                      open('scan')
                    }}
                  >
                    <Move3D /> Multi-pose
                  </button>
                )}
                <button
                  disabled={s.locked || !canChange}
                  onClick={() => calibration()}
                >
                  <Focus />
                  Calibrate workspace
                </button>
              </div>
            )}
            <div className="devices">
              {devices.map((d) => (
                <button
                  key={d.name}
                  onClick={() => open('devices')}
                  title={d.info}
                >
                  <i
                    className={'dot ' + (online && d.status ? 'green' : 'off')}
                  />
                  {d.name}
                </button>
              ))}
            </div>
          </section>
          <section
            inert={!!dialog || expand === 'camera'}
            className={'panel twin ' + (expand === 'arm' ? 'large' : '')}
          >
            <div className="bar">
              <h2>
                <Box />
                Digital twin
              </h2>
              <div className="flex gap-2 items-center">
                <button
                  className="icon"
                  title="Reset view"
                  aria-label="Reset view"
                  onClick={() => home(reset + 1)}
                >
                  <RotateCcw />
                </button>
                {maximize('arm')}
              </div>
            </div>
            <div className="armScene">
              <Scene
                twin
                reviewing={reviewing}
                floor={s?.floor}
                workspace={s?.workspace}
                pose={armPose}
                reset={reset}
                goal={s?.goal}
                prediction={active}
                cursor={playback?.index}
                points={playback?.points ?? s?.points}
              />
              {reviewing ? (
                <div className="reviewTools">
                  <div
                    className="tabs reviewTabs"
                    role="group"
                    aria-label="Twin view"
                  >
                    <button
                      aria-pressed={track === 'policy'}
                      disabled={phase !== 'preview'}
                      onClick={() => select('policy')}
                    >
                      Policy
                    </button>
                    {s?.previewId && (
                      <button
                        aria-pressed={track === 'taught'}
                        onClick={() => select('taught')}
                      >
                        Taught
                      </button>
                    )}
                    <button
                      aria-pressed={track === 'current'}
                      onClick={() => select('current')}
                    >
                      Current
                    </button>
                  </div>
                  {previewError ? (
                    <button className="reloadTrack" onClick={reload}>
                      Reload preview
                    </button>
                  ) : (
                    <span className="trackNote">
                      {track === 'current'
                        ? 'Live pose'
                        : active
                          ? trackNote
                          : 'Loading…'}
                    </span>
                  )}
                </div>
              ) : (
                <div className="axis">
                  <Orbit size={13} />
                  {s?.goal
                    ? 'Alignment target'
                    : !s?.arm
                      ? 'Reference'
                      : 'SO-101'}
                </div>
              )}
            </div>
            <Timeline player={player} taught={track === 'taught'} />
          </section>
          <section className="panel training" inert={!!dialog || expanded}>
            <div className="trainHeading">
              <span className="kicker">
                {step >= 0
                  ? `RANGE ${step + 1}/4`
                  : s?.rangesOnly
                    ? 'WEARABLE'
                    : 'SESSION'}
              </span>
              {s && !simulation && (
                <div
                  className="tabs teachMethod"
                  role="group"
                  aria-label="Teaching method"
                >
                  <button
                    aria-pressed={!hand}
                    disabled={!canChange}
                    title="Follow PAUL’s wearable"
                    onClick={() => send('method', { target: 'paul' })}
                  >
                    <Radio /> PAUL
                  </button>
                  <button
                    aria-pressed={hand}
                    disabled={!canChange}
                    title="Guide the relaxed SO-101 and gripper"
                    onClick={() => send('method', { target: 'hand' })}
                  >
                    <Hand /> By hand
                  </button>
                </div>
              )}
              <button
                className="icon"
                onClick={() => open('help')}
                title="How to teach"
                aria-label="How to teach"
              >
                <CircleHelp />
              </button>
            </div>
            <h3>
              {waiting
                ? 'Connecting'
                : step >= 0
                  ? rangeTitles[step]
                  : (phase === 'capture' || phase === 'range_ready') &&
                      s.calibration === 'recenter'
                    ? 'Recenter PAUL'
                    : phase === 'capture' && s.calibration === 'b'
                      ? 'Lower your arm'
                      : release
                        ? 'Support the arm'
                        : hand && phase === 'teaching'
                          ? 'Recording by hand'
                          : !simulation && phase === 'idle'
                            ? 'Hardware setup'
                            : phaseName[phase]}
              {s?.remaining ? <span> · {Math.ceil(s.remaining)}s</span> : null}
            </h3>
            {step >= 0 && <RangeProgress step={step} angles={s?.rangeAngles} />}
            <p>
              {waiting
                ? 'Waiting for Damascus…'
                : phase === 'idle'
                  ? simulation
                    ? 'Guide PAUL with the wearable and preview what it learns.'
                    : !s.registered
                      ? 'Choose Paper or Phone below the camera. Click the selected button to edit the marker size.'
                      : hand
                        ? 'Guide the arm by hand. During recording, ↑ opens and ↓ closes the gripper.'
                        : !s.wearable
                          ? 'Connect the PAUL boards on ' +
                            s.ports.slice(1).join(' and ') +
                            '.'
                          : needRanges
                            ? 'Learn four poses once with the arm still, or start setup to learn them before following.'
                            : 'Four ranges saved. Start setup for a quick forward recenter.'
                  : phase === 'processing' && s.previewId
                    ? 'Simulating on the twin · model call ' +
                      (s.queryNumber || 1) +
                      ' of up to ' +
                      s.queryLimit
                    : phase === 'preview'
                      ? track === 'taught'
                        ? s.samples +
                          ' observations · ' +
                          clock(s.elapsed) +
                          (simulation
                            ? ' · Simulated example'
                            : ' · Your demonstration')
                        : track === 'current'
                          ? 'Current scene · switch to Policy to watch the prediction.'
                          : pred
                            ? (pred.queries
                                ? s.liveQuery && !simulation
                                  ? 'Live start · '
                                  : 'Simulated · '
                                : '') +
                              outcome(pred) +
                              (pred.queries
                                ? ' · ' + pred.queries + ' model calls'
                                : '') +
                              (risky ? ' · ' + risky + ' held' : '')
                            : previewError
                              ? 'Could not load this timeline. Choose Reload preview.'
                              : 'Loading prediction…'
                      : phase === 'teaching'
                        ? String(s.samples) +
                          ' observations · ' +
                          clock(s.elapsed) +
                          (hand
                            ? ` · Jaws ${Math.round(s.pose[5])}% open. Support the arm.`
                            : s.clawInput === 'center'
                              ? ' · Center the joystick to unlock grip control.'
                              : s.clawInput === 'waiting'
                                ? ' · Gripper holding. Move joystick Y to take control.'
                                : s.clawInput === 'active'
                                  ? ` · Jaws ${Math.round(s.pose[5])}% open`
                                  : '')
                        : s.message}
            </p>
            {hand && phase === 'teaching' && s?.handGrip && (
              <div className="jawKeys">
                {s.handKeys ? (
                  <span>
                    <kbd>↑</kbd> Open <kbd>↓</kbd> Close
                  </span>
                ) : (
                  <span>Use the recording tab</span>
                )}
                <span role="status">{jawLabels[s.handGrip.state]}</span>
                <small>
                  {s.handGrip.powered
                    ? 'Gripper powered'
                    : 'Keys power jaws · Keep clear'}
                  {' · Load '}
                  {s.handGrip.load}/{s.handGrip.limit}
                  {s.handGrip.peak >= s.handGrip.limit &&
                    ` · Peak ${s.handGrip.peak}`}
                </small>
              </div>
            )}
            {hand &&
              s?.jawPowered &&
              !['teaching', 'relaxing'].includes(phase) && (
                <small className="bridgeInfo">
                  Gripper powered · Stop releases the jaws.
                </small>
              )}
            {s?.savedSkill && (
              <div className="savedNote">
                {s.savedSkill.state === 'saving' ? (
                  <span role="status">Saving demo…</span>
                ) : s.savedSkill.state === 'saved' ? (
                  <button disabled={!canChange} onClick={() => open('skills')}>
                    <Check />
                    Saved to Skills <ChevronRight />
                  </button>
                ) : (
                  <button
                    className="saveFailure"
                    disabled={!canChange}
                    onClick={() => send('save_again')}
                  >
                    <AlertCircle />
                    Save failed · Retry save
                  </button>
                )}
              </div>
            )}
            {release && (
              <label className="supportCheck">
                <input
                  type="checkbox"
                  checked={supported}
                  disabled={!canChange}
                  onChange={(e) =>
                    support(e.target.checked ? s.revision : null)
                  }
                />
                The arm is resting and supported.
              </label>
            )}
            {!!s?.bridged && (
              <small className="bridgeInfo">
                {s.bridged} estimated frames included after the {partName(s).toLowerCase()}
                reappeared.
              </small>
            )}
            {!!s?.covered && (
              <small className="bridgeInfo">
                {s.trackingQuality?.trayCovered ? 'Tray' : partName(s)} hidden · waiting to verify its position
              </small>
            )}
            {phase === 'preview' && !simulation && active?.check?.problem && (
              <small className="graspIssue" role="status">
                <strong>Pickup check · </strong>
                {active.check.problem}
              </small>
            )}
            <div className="row">
              <button
                disabled={
                  waiting ||
                  (release && (!supported || !canChange)) ||
                  !!s?.covered ||
                  (!main && !canRetryArm)
                }
                className="primary"
                onClick={() =>
                  canRetryArm
                    ? send('prepare')
                    : release
                      ? send('hand_begin', { supported })
                      : main && send(main[0])
                }
              >
                {canRetryArm
                  ? 'Retry arm connection'
                  : main
                    ? main[1]
                    : phaseName[phase]}
                {canRetryArm ? (
                  <RotateCcw />
                ) : !main ? (
                  <LoaderCircle className="spin" />
                ) : (
                  <ArrowRight />
                )}
              </button>
              {phase === 'range_ready' && s?.calibration === 'd' && (
                <button
                  className="again rangeButton"
                  title="Keep your forward reference and continue to the left reach"
                  disabled={waiting || !s.wearable}
                  onClick={() => send('zero_lift')}
                >
                  Use 0°
                </button>
              )}
              {!simulation &&
                !hand &&
                ['idle', 'stopped', 'error'].includes(phase) &&
                !s?.samples && (
                  <button
                    className="again rangeButton"
                    title="Recenter, then learn four poses without moving the robot"
                    disabled={!s?.wearable || !canChange}
                    onClick={() => send('ranges')}
                  >
                    <Move3D size={16} /> {rangeButton}
                  </button>
                )}
              {phase === 'preview' && (
                <button
                  title="Predict again from the original starting scene"
                  className="again"
                  onClick={() => send('preview')}
                >
                  <RotateCcw /> Retry
                </button>
              )}
              {phase === 'preview' && !simulation && (
                <button
                  title="Predict from the latest arm and object positions"
                  className="again"
                  onClick={() => send('live')}
                >
                  Use live
                </button>
              )}
              {(phase === 'error' || phase === 'stopped') &&
                (s?.samples ?? 0) >= 10 && (
                  <button className="again" onClick={() => send('preview')}>
                    Preview
                  </button>
                )}
            </div>
          </section>
        </div>
        <section
          inert={!!dialog || expanded}
          className={'panel agent ' + (isVoice ? 'hearing' : '')}
        >
          <button
            aria-label="Talk to PAUL"
            title="Talk to PAUL"
            className="orb"
            onClick={() => send('voice')}
          >
            <span />
            {Array.from({ length: 7 }, (_, i) => (
              <i
                key={i}
                style={{
                  height:
                    [6, 13, 23, 31, 17, 22, 8][i] * (1 + (s?.level || 0) * 0.5),
                  animationDelay: i * 83 + 'ms',
                }}
              />
            ))}
          </button>
          <div className="speech" aria-live="polite">
            <div className="name">
              PAUL <span>✦ Gemini</span>
            </div>
            <div className={s?.notice ? 'warn' : ''}>{assistantText}</div>
            {s?.transcript && !isVoice && <small>You · {s.transcript}</small>}
          </div>
          <form
            onSubmit={(e) => {
              e.preventDefault()
              if (text.trim()) {
                send('voice', { text })
                type('')
              }
            }}
          >
            <input
              aria-label="Ask PAUL"
              ref={input}
              placeholder={isVoice ? assistantText : 'Ask PAUL…'}
              disabled={waiting || isVoice}
              value={text}
              onChange={(e) => type(e.target.value)}
            />
            <button
              disabled={waiting}
              type="button"
              className="mic"
              aria-label={
                isVoice ? 'Cancel listening' : text ? 'Send' : 'Speak'
              }
              onClick={() => {
                send('voice', text ? { text } : {})
                type('')
              }}
            >
              {isVoice ? <X /> : text ? <SendHorizontal /> : <Mic />}
            </button>
          </form>
        </section>
      </main>
      )}
      {drawing && canDraw && s && (
        <Survey
          key={drawing + JSON.stringify(s.workspace)}
          s={s}
          kind={drawing}
          close={() => setDrawing(null)}
          apply={(action, data) => {
            send(action, data)
            setDrawing(null)
            setView('mask')
          }}
        />
      )}
      {dialog === 'skills' && s && (
        <Skills station={s} send={send} online={online} close={() => open('')} />
      )}
      {scanOpen && s && (
        <PadScan s={s} online={online} send={send} close={() => open('')} />
      )}
      {dialog && dialog !== 'skills' && !scanOpen && (
        <div className="backdrop" onClick={() => open('')}>
          <article
            role="dialog"
            aria-label="PAUL controls"
            aria-modal="true"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex justify-between items-center">
              <h2>
                {dialog === 'devices'
                  ? 'Devices & settings'
                  : dialog === 'workspace'
                    ? 'Workspace calibration'
                    : 'Teaching PAUL'}
              </h2>
              <button
                className="icon"
                aria-label="Close"
                onClick={() => open('')}
              >
                <X />
              </button>
            </div>
            {dialog === 'workspace' && s ? (
              <Calibration
                s={s}
                initialSource={editSource}
                enabled={canChange}
                apply={(measurements) => {
                  send('workspace', measurements)
                  choose('')
                  setView('mask')
                  open('')
                }}
                sample={selectTarget}
                survey={survey}
              />
            ) : dialog === 'devices' ? (
              <>
                {[
                  ...devices,
                  {
                    name: 'Gemini API',
                    status: s?.gemini,
                    info: s?.gemini
                      ? 'Key configured · voice and text only'
                      : 'No key · use manual controls',
                    icon: AudioLines,
                  },
                ].map((d) => (
                  <div key={d.name} className="device">
                    <d.icon />
                    <div>
                      <strong>{d.name}</strong>
                      <small>{d.info}</small>
                    </div>
                    <i className={'dot ' + (d.status ? 'green' : 'off')} />
                  </div>
                ))}
                <p>
                  {simulation
                    ? 'Simulation uses generated observations and the local policy. Switch to Real with M to open the Orbbec camera.'
                    : s?.registered
                      ? 'Marker located. Check the pivot crosshair in Mask. Detected ' +
                        (s.labels.map((name) => name === 'Block' ? partName(s) : name).join(', ') || 'none')
                      : 'Choose Paper or Phone below the camera. Keep one marker fixed on the work surface.'}
                </p>
                <a
                  className="option"
                  href="/phone-scan.png"
                  target="_blank"
                  rel="noreferrer"
                >
                  <QrCode /> Show QR for phone marker <ChevronRight />
                </a>
                <a
                  className="option"
                  href="/table-marker.pdf"
                  target="_blank"
                  rel="noreferrer"
                >
                  <Focus />
                  Print 80 mm marker
                  <ChevronRight />
                </a>
                {!simulation && (
                  <>
                    <button className="option" onClick={() => calibration()}>
                      <Focus />
                      Calibrate workspace
                      <ChevronRight />
                    </button>
                    {['rim', 'bottle', 'can', 'block', 'tray'].map((target) => (
                      <button
                        key={target}
                        disabled={!canChange || !s?.camera}
                        className="option"
                        onClick={() => selectTarget(target)}
                      >
                        <MousePointer2 />
                        Select {target} in RGB
                        <ChevronRight />
                      </button>
                    ))}
                    {!hand && (
                      <>
                        <button
                          className="option"
                          disabled={!canChange || !s?.wearable}
                          onClick={() => {
                            send('ranges')
                            open('')
                          }}
                        >
                          <Move3D />
                          {rangeButton}
                          <ChevronRight />
                        </button>
                        {s?.rangesSaved &&
                          s.rangeAngles &&
                          !s.rangesOnly &&
                          canChange && (
                            <RangeProgress step={4} angles={s.rangeAngles} />
                          )}
                      </>
                    )}
                    {!hand &&
                      s?.mounted &&
                      [
                        'idle',
                        'preparing',
                        'ready',
                        'error',
                        'stopped',
                        'preview',
                      ].includes(phase) && (
                        <button
                          className="option"
                          onClick={() => {
                            send('remount')
                            open('')
                          }}
                        >
                          <Glasses />
                          Redo wearable mounting
                          <ChevronRight />
                        </button>
                      )}
                  </>
                )}
                <button className="option" onClick={() => send('sound')}>
                  {s?.sound ? <Volume2 /> : <VolumeX />}
                  {s?.sound ? 'Mute spoken guidance' : 'Enable spoken guidance'}
                  <ChevronRight />
                </button>
                <button className="option" onClick={() => open('help')}>
                  <CircleHelp />
                  How to teach
                  <ChevronRight />
                </button>
              </>
            ) : (
              <>
                <p>
                  Double-press the joystick or tap the microphone, then say
                  “Help me train PAUL.” Wait for a pause to send the request.
                  You can also use Start setup without Gemini.
                </p>
                <p>
                  In Real mode, Align base marks the bottom turning joint and
                  the forward direction. Select or outline both objects in RGB.
                  Check both highlights, the pivot and +X in Mask. Clear the
                  arm’s workspace before confirming calibration.
                </p>
                {hand ? (
                  <p>
                    By hand uses the measured SO-101 joints and gripper. Rest
                    and support the arm before releasing torque. Guide it only
                    after recording starts. Tap ↑ to open or ↓ to close. The
                    first press powers only the jaws. Keep fingers clear.
                    Closing stops at 500 raw load counts or the end of travel.
                    Sustained overload releases the jaws. Finish and Hold stop
                    motion. Use Stop to release torque.
                  </p>
                ) : (
                  <>
                    <p>
                      Reach forward comfortably, palm down, to recenter. For a
                      new mounting, lower your arm when prompted. Learn four
                      ranges once by bending your elbow, setting your upper arm
                      height, then reaching left and right. Your elbow can stay
                      bent for the shoulder step. Choose Use 0° to skip lifting.
                      Click once in each pose and hold still. Settings → Redo
                      ranges repeats this without moving the robot.
                    </p>
                    <p>
                      During setup, return to the forward pose after the last
                      capture. The arm aligns and follows after the countdown.
                    </p>
                    <p>
                      The gripper holds its starting position during alignment.
                      When Teaching appears, center the stick, then move it
                      along Y to take control. After that, center means half
                      open. Keep the stick at the opening you want while
                      carrying the object. Click once to finish and preview on
                      the digital twin.
                    </p>
                  </>
                )}
                <p>
                  Taught shows the demonstration. Policy simulates successive
                  predictions on the twin and estimates when the part moves with
                  the gripper. Current shows the latest pose. Preview controls
                  never move the real arm.
                </p>
                <p className="warn">
                  <AlertCircle /> Hold the joystick for 0.7 seconds, press Esc
                  or click Hold to pause. Stop turns off all six motors and the
                  arm can fall. Keep hardware power cutoff within reach.
                </p>
                <button className="option" onClick={() => open('devices')}>
                  <Settings2 />
                  Devices & settings
                  <ChevronRight />
                </button>
              </>
            )}
          </article>
        </div>
      )}
    </div>
  )
}
// A saved review has no station socket, camera stream or hardware controls.
const reviewId = new URLSearchParams(location.search).get('review')
createRoot(document.getElementById('root')!).render(
  reviewId !== null ? (
    <Skills
      reviewId={reviewId}
      online={false}
      close={() => location.assign('/')}
    />
  ) : (
    <App />
  ),
)
