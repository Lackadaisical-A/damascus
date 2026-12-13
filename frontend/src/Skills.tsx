import { useEffect, useRef, useState } from 'react'
import {
  Archive,
  Check,
  Hand,
  Library,
  ExternalLink,
  LoaderCircle,
  Pencil,
  Play,
  Radio,
  Box,
  Waypoints,
  X,
} from 'lucide-react'
import { outcome, type Preview, type Snapshot, type Workspace } from './config'
import { usePlayer } from './usePreview'
import Timeline, { clock } from './Timeline'
import Scene from './Scene'
import TransferRun from './TransferRun'

type Skill = {
  id: string
  title: string
  created: string
  duration: number
  count: number
  estimated: number
  source: 'hand' | 'paul' | 'simulation'
  floor: number
  workspace: Workspace
  model: { name: string; sha256: string }
  compatible: boolean
  hasDemo: boolean
  hasPolicy: boolean
  recovery?: {
    sourceId: string
    trimSeconds: number
    modeledCount: number
    originalGapMm: number
    waypoints: number[]
  }
}

type FingerSnapshot = {
  forwardMm: number
  leftMm: number
  diameterMm: number
  matches: number
  modelGapMm: number
  visibleGapMm: number
  mismatchMm: number
  outOfTolerance: boolean
  limitMm?: number
  deskDeltaMm?: number
  pickupCheck?: 'passed' | 'failed' | 'outside'
  table?: { pickupRmsMm: number; pickupTiles: number }
  tableIssue?: string
}

function FingerResult({ gap }: { gap: FingerSnapshot }) {
  const reach = Math.abs(gap.forwardMm)
  const side = Math.abs(gap.leftMm)
  return (
    <div className="liftCheck" role="status">
      <strong>
        {reach < 1 ? 'Reach centered' : reach + (gap.forwardMm > 0 ? ' mm short' : ' mm past bottle')}
        {' · '}
        {side < 1 ? 'Centered sideways' : side + (gap.leftMm > 0 ? ' mm right' : ' mm left')}
      </strong>
      <span>
        Snapshot at taught grip · Both fingers seen in {gap.matches}/3 frames · Bottle Ø {gap.diameterMm} mm
      </span>
      <span>
        Tip clearance · Camera ≈ {gap.visibleGapMm} mm · Model {gap.modelGapMm} mm
      </span>
      {gap.deskDeltaMm != null && (
        <span>
          Table near bottle · {gap.deskDeltaMm} mm vs current plane
          {gap.table && ' · Wide fit ' + gap.table.pickupRmsMm + ' mm RMS across ' + gap.table.pickupTiles + ' patches'}
        </span>
      )}
      {gap.tableIssue && <span>Table check · {gap.tableIssue}</span>}
      {gap.pickupCheck && (
        <strong>{gap.pickupCheck === 'outside'
          ? 'Outside pickup height or away from bottle'
          : gap.pickupCheck === 'passed'
            ? 'Pickup-height alignment passed · Snapshot only'
            : 'Pickup-height alignment unverified'}</strong>
      )}
      {gap.outOfTolerance ? (
        <strong>Alignment off by {gap.mismatchMm} mm ({gap.limitMm ?? 12} mm limit). Closing blocked at this pose.</strong>
      ) : gap.visibleGapMm < 10 ? (
        <strong>Too close to the table. Closing blocked at this pose.</strong>
      ) : (
        <span>Camera and model differ by {gap.mismatchMm} mm. Snapshot only.</span>
      )}
    </div>
  )
}
type Catalog = { skills: Skill[]; skipped: number }
const sources = { hand: 'By hand', paul: 'PAUL', simulation: 'Sim' }
const icons = { hand: Hand, paul: Radio, simulation: Box }
const when = new Intl.DateTimeFormat(undefined, {
  month: 'short',
  day: 'numeric',
  hour: 'numeric',
  minute: '2-digit',
})
async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch('/api/skills' + path, {
    cache: 'no-store',
    ...options,
  })
  if (!res.ok) {
    const data = await res.json().catch(() => null)
    throw new Error(
      typeof data?.detail === 'string'
        ? data.detail
        : 'Could not open the skill.',
    )
  }
  return res.json()
}

type Props = {
  station?: Snapshot
  send?: (action: string, data?: object) => void
  reviewId?: string
  online: boolean
  close: () => void
}
export default function Skills({
  station,
  reviewId,
  online,
  close,
  send,
}: Props) {
  const [catalog, set] = useState<Catalog>()
  const [selected, select] = useState(reviewId ?? station?.savedSkill?.id)
  const [error, report] = useState(false)
  const [retry, refresh] = useState(0)
  useEffect(() => {
    const c = new AbortController()
    report(false)
    request<Catalog>('', { signal: c.signal })
      .then((value) => {
        if (!c.signal.aborted) set(value)
      })
      .catch(() => {
        if (!c.signal.aborted) report(true)
      })
    return () => c.abort()
  }, [retry, station?.savedSkill?.id, station?.phase])
  const skill =
    catalog?.skills.find((k) => k.id === selected) ??
    (station ? catalog?.skills[0] : undefined)
  const update = (item: Skill) =>
    set(
      (c) =>
        c && {
          ...c,
          skills: c.skills.map((x) => (x.id === item.id ? item : x)),
        },
    )
  return (
    <div
      className={station ? 'backdrop' : 'backdrop soloReview'}
      onClick={station ? close : undefined}
    >
      <article
        role="dialog"
        aria-label="Saved skills"
        aria-modal="true"
        className="library"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="libraryHeading">
          <h2>
            <Library />
            {station ? 'Saved skills' : 'Saved skills · View only'}
          </h2>
          <button
            autoFocus
            className="icon"
            onClick={close}
            aria-label="Close skills"
          >
            <X />
          </button>
        </div>
        {error ? (
          <p role="alert">
            Couldn’t load the library.{' '}
            <button onClick={() => refresh((n) => n + 1)}>Try again</button>
          </p>
        ) : !catalog ? (
          <p role="status">Opening your library…</p>
        ) : !skill && !station ? (
          <p role="alert">
            This saved take is unavailable. <a href="/">Return to PAUL</a>
          </p>
        ) : !skill ? (
          <div className="noSkills">
            <Archive />
            <h3>Your first skill starts here</h3>
            <p>
              Finish a demonstration to save it automatically on this computer.
            </p>
          </div>
        ) : (
          <div className="libraryBody">
            <nav className="skillList" aria-label="Demonstrations">
              {catalog.skills.map((item) => {
                const Icon = icons[item.source]
                return (
                  <button
                    key={item.id}
                    disabled={station?.phase === 'transfer'}
                    onClick={() => select(item.id)}
                    aria-pressed={skill.id === item.id}
                  >
                    <span>
                      <Icon /> {sources[item.source]} ·{' '}
                      {item.hasDemo ? clock(item.duration) : 'Preview only'}
                    </span>
                    <strong>{item.title}</strong>
                    <time dateTime={item.created}>
                      {when.format(new Date(item.created))}
                    </time>
                  </button>
                )
              })}
            </nav>
            <SkillView
              key={skill.id}
              skill={skill}
              send={send}
              update={update}
              station={station}
              online={online}
              recovered={catalog.skills.find(
                (x) => x.recovery?.sourceId === skill.id,
              )}
              original={catalog.skills.find(
                (x) => x.id === skill.recovery?.sourceId,
              )}
              onRecover={(copy) => {
                set((c) => c && { ...c, skills: [copy, ...c.skills] })
                select(copy.id)
              }}
              onSelect={select}
            />
          </div>
        )}
        {catalog?.skipped ? (
          <small role="alert">
            Skipped {catalog.skipped} unreadable entries.
          </small>
        ) : null}
        <footer>
          Saved on this computer · No camera video or microphone recordings
        </footer>
      </article>
    </div>
  )
}

function SkillView({
  skill,
  station: s,
  send,
  online,
  update,
  recovered,
  original,
  onRecover,
  onSelect,
}: {
  skill: Skill
  send: Props['send']
  station?: Snapshot
  online: boolean
  update: (item: Skill) => void
  recovered?: Skill
  original?: Skill
  onRecover: (item: Skill) => void
  onSelect: (id: string) => void
}) {
  const [title, edit] = useState<string | null>(null)
  const [tab, select] = useState<'taught' | 'policy'>(
    skill.hasDemo && (!skill.hasPolicy || (s && !skill.recovery))
      ? 'taught'
      : 'policy',
  )
  const [track, setTrack] = useState<Preview>()
  const [savedCheck, setSavedCheck] = useState<Preview['check']>()
  const check = track?.check ?? (tab === 'taught' ? savedCheck : undefined)
  const [live, setLive] = useState(false)
  const [running, run] = useState(false)
  const [checking, checkPath] = useState(false)
  const [fingerCheck, setFingerCheck] = useState<FingerSnapshot | string>('')
  const [routeRevision, setRouteRevision] = useState(-1)
  const moving = !!s?.transferActive
  const rimGrasp = s?.bottle?.rimVisible !== undefined
  const [pending, setPending] = useState(false)
  const [error, report] = useState('')
  const [version, refresh] = useState(0)
  const job = useRef<AbortController | null>(null)
  const loading = useRef<AbortController | null>(null)
  const player = usePlayer(track, tab + version, running || moving)
  const { scene } = player
  const base = '/' + skill.id + '/'
  const enabled =
    !!s &&
    online &&
    s.policy &&
    s.changeable &&
    ['idle', 'preview', 'stopped', 'error'].includes(s.phase) &&
    !running &&
    skill.compatible
  const canLive =
    enabled && s.mode === 'hardware' && s.arm && s.stableTargets && s.registered
  useEffect(() => setFingerCheck(''), [s?.revision])
  async function checkFingers() {
    const c = new AbortController()
    job.current = c
    setPending(true)
    setFingerCheck('Checking both fingers in depth…')
    try {
      const gap = await request<FingerSnapshot>(base + 'fingers', {
        method: 'POST',
        signal: c.signal,
      })
      if (!c.signal.aborted) setFingerCheck(gap)
    } catch (e) {
      if (!c.signal.aborted) setFingerCheck((e as Error).message)
    } finally {
      setPending(false)
    }
  }
  function show(which: 'taught' | 'policy') {
    loading.current?.abort()
    const c = new AbortController()
    loading.current = c
    select(which)
    setTrack(undefined)
    report('')
    setLive(false)
    request<Preview>(base + which, { signal: c.signal })
      .then((p) => {
        if (!c.signal.aborted) {
          setTrack(
            !p.check && which === 'taught' && savedCheck
              ? { ...p, check: savedCheck }
              : p,
          )
          if (p.check) setSavedCheck(p.check)
        }
      })
      .catch((e) => {
        if (!c.signal.aborted) report(e.message)
      })
  }
  useEffect(() => {
    show(tab)
    return () => {
      job.current?.abort()
      loading.current?.abort()
    }
  }, [base])
  async function rename() {
    if (!title?.trim()) return
    setPending(true)
    report('')
    try {
      update(
        await request<Skill>(base + 'rename', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ title }),
        }),
      )
      edit(null)
    } catch {
      report('Could not rename this skill. Try again.')
    } finally {
      setPending(false)
    }
  }
  async function predict(fromLive: boolean, physical = false) {
    setFingerCheck('')
    const c = new AbortController()
    loading.current?.abort()
    job.current = c
    report('')
    setRouteRevision(-1)
    checkPath(physical)
    run(true)
    try {
      const p = await request<Preview>(
        base + 'predict?live=' + fromLive + '&physical=' + physical,
        {
          method: 'POST',
          signal: c.signal,
        },
      )
      if (!c.signal.aborted) {
        if (!fromLive) update({ ...skill, hasPolicy: true })
        select('policy')
        if (p.transferId) setRouteRevision(s?.revision ?? -1)
        setLive(fromLive)
        setTrack(p)
        refresh((n) => n + 1)
      }
    } catch (e) {
      if (!c.signal.aborted) report((e as Error).message)
    } finally {
      run(false)
      checkPath(false)
    }
  }
  async function recover() {
    const c = new AbortController()
    job.current = c
    setPending(true)
    report('')
    try {
      const copy = await request<Skill>(base + 'recover', {
        method: 'POST',
        signal: c.signal,
      })
      if (!c.signal.aborted) onRecover(copy)
    } catch (e) {
      if (!c.signal.aborted) report((e as Error).message)
    } finally {
      setPending(false)
    }
  }
  return (
    <section className="skillView">
      {title === null ? (
        <div className="skillName">
          <h3>{skill.title}</h3>
          {s && (
            <a
              href={'/?review=' + skill.id}
              target="_blank"
              rel="noopener"
              className="icon"
              title="Open a view-only review"
              aria-label="Open a view-only review"
            >
              <ExternalLink />
            </a>
          )}
          {s && (
            <button
              className="icon"
              title="Rename"
              aria-label="Rename skill"
              onClick={() => edit(skill.title)}
              disabled={running}
            >
              <Pencil />
            </button>
          )}
        </div>
      ) : (
        <form
          className="skillName"
          onSubmit={(e) => {
            e.preventDefault()
            void rename()
          }}
        >
          <input
            aria-label="Skill name"
            value={title}
            maxLength={64}
            autoFocus
            onChange={(e) => edit(e.target.value)}
          />
          <button
            aria-label="Save name"
            className="icon"
            disabled={!title.trim() || pending}
          >
            <Check />
          </button>
          <button
            type="button"
            aria-label="Cancel rename"
            className="icon"
            onClick={() => edit(null)}
          >
            <X />
          </button>
        </form>
      )}
      <div className="skillInfo">
        {skill.hasDemo
          ? skill.count +
            ' samples' +
            (skill.estimated ? ' · ' + skill.estimated + ' estimated' : '')
          : 'Preview only'}{' '}
        · {skill.workspace.height} mm drop ·{' '}
        <span title={skill.model.sha256}>{skill.model.name}</span>
      </div>
      {skill.recovery && (
        <div className="recoveryInfo">
          <Waypoints size={16} />
          <div>
            <strong>
              {skill.recovery.waypoints.length} waypoints · Measured arm motion
            </strong>
            <span>
              Object path estimated from the first view and gripper motion.
            </span>
          </div>
          {original && (
            <button
              onClick={() => onSelect(original.id)}
              disabled={running || moving}
            >
              Original
            </button>
          )}
        </div>
      )}
      <div className="savedTwin">
        <div className="savedScene">
          {track && scene ? (
            <Scene
              twin
              reviewing
              floor={live && s ? s.floor : skill.floor}
              workspace={live && s ? s.workspace : skill.workspace}
              pose={moving ? s?.pose : scene.pose}
              prediction={track}
              points={moving ? s?.points : scene.points}
              cursor={moving ? undefined : scene.index}
              reset={0}
            />
          ) : (
            !error && <LoaderCircle className="spin" />
          )}
          {running && (
            <div className="skillBusy">
              <LoaderCircle className="spin" />
              {checking
                ? 'Checking the real path · Motors idle'
                : 'Predicting on the twin…'}
            </div>
          )}
        </div>
        <Timeline player={player} taught={tab === 'taught'} />
      </div>
      <div className="skillActions">
        <div className="tabs" role="group" aria-label="Saved view">
          {skill.hasDemo && (
            <button
              aria-pressed={tab === 'taught'}
              disabled={running || moving}
              onClick={() => show('taught')}
            >
              Taught
            </button>
          )}
          {(skill.hasPolicy || live) && (
            <button
              aria-pressed={tab === 'policy'}
              disabled={running || moving || !skill.hasPolicy}
              onClick={() => show('policy')}
            >
              Policy
            </button>
          )}
        </div>
        {s && skill.hasDemo && (
          <>
            <button
              disabled={!enabled || pending}
              className="primary"
              onClick={() => predict(false)}
            >
              <Play />
              Predict
            </button>
            {skill.source !== 'simulation' && (
              <button
                disabled={!canLive || pending}
                className="again"
                title="Use the current measured scene on the twin"
                onClick={() => predict(true)}
              >
                Use live
              </button>
            )}
          </>
        )}
      </div>
      <p role="status">
        {error ||
          (track?.transferId
            ? track.feedback
              ? 'Physical preview · Centered bottle grasp with live checks'
              : 'Physical preview · Single pass'
            : !skill.hasDemo
              ? 'This entry has a saved prediction only. Teach the task again to create a reusable skill.'
              : !skill.compatible
                ? 'Saved with a different model version. Playback is available.'
                : tab === 'policy' && track
                  ? (live ? 'Live start · ' : 'Simulated · ') + outcome(track) +
                    (skill.source !== 'simulation' && !track.bottleFit && track.picked
                      ? ' · Estimated grasp, pad contact unverified'
                      : '')
                  : s
                    ? skill.recovery
                      ? 'Select Predict to test the recovered pick on the digital twin.'
                      : 'Predict runs this example on the digital twin. The real arm stays untouched.'
                    : 'Teaching example · View only')}
        {!error && tab === 'policy' && track?.attempts && (
          <>
            {' '}
            · {track.attempts.length}{' '}
            {track.attempts.length === 1 ? 'forecast' : 'forecasts'}
            {track.retained && ' · Previous successful preview kept on disk'}
          </>
        )}
      </p>
      {s &&
        send &&
        s.mode === 'hardware' &&
        skill.source !== 'simulation' &&
        skill.hasDemo && (
          <div className="realPath">
            <div className="realHeader">
              <strong>
                <Waypoints size={16} /> SO-101 · Physical run
              </strong>
              <button
                className="again"
                disabled={!enabled || pending || rimGrasp || !!s.can || !s.arm || !s.registered || !s.modelFit || s.locked || !s.manualTargets}
                onClick={() => void checkFingers()}
                title="Measure the current open grasp without moving the arm"
              >
                Check fingers
              </button>
              <button
                className="again"
                disabled={
                  !enabled ||
                  pending ||
                  !!s.can ||
                  rimGrasp ||
                  !s.arm ||
                  !s.registered ||
                  !s.manualTargets ||
                  !s.stableTargets ||
                  !s.modelFit ||
                  s.locked
                }
                onClick={() => void predict(true, true)}
              >
                {checking ? 'Checking…' : 'Check real path'}
              </button>
            </div>
            {fingerCheck && (typeof fingerCheck === 'string'
              ? <span role="status">{fingerCheck}</span>
              : <FingerResult gap={fingerCheck} />)}
            {track?.transferId && routeRevision >= 0 ? (
              <TransferRun
                key={track.transferId}
                token={track.transferId}
                revision={routeRevision}
                station={s}
                online={online}
                send={send}
                gap={track.clearanceMm}
                width={track.graspWidthMm}
                feedback={!!track.feedback}
              />
            ) : !fingerCheck && (
              <span>
                {rimGrasp
                  ? 'Use hand teaching and 3D preview for a rim grasp. The physical planner grips a small bottle by its sides.'
                  : s.can
                  ? 'The can supports hand teaching and 3D preview. Physical runs require a bottle.'
                  : !s.arm
                  ? 'Connect the arm in Calibration first.'
                  : !s.modelFit
                    ? 'Apply the fitted joint model in Calibration first.'
                    : s.locked
                      ? 'Replace the marker and unlock the camera.'
                      : !s.registered
                        ? 'Show the table marker.'
                        : !s.manualTargets || !s.stableTargets
                          ? 'Outline the bottle and tray and keep them visible.'
                          : 'Fit the bottle between both pads and preview the route. Checking leaves the motors unchanged.'}
              </span>
            )}
          </div>
        )}
      {track && check?.problem && (
        <p className="graspIssue" role="status">
          <strong>Pickup check · </strong>
          {check.problem}
        </p>
      )}
      {!skill.recovery && recovered ? (
        <button
          className="recoveryLink"
          disabled={running}
          onClick={() => onSelect(recovered.id)}
        >
          <Waypoints size={15} /> Open recovered skill
        </button>
      ) : (
        s &&
        !skill.recovery &&
        skill.hasDemo &&
        skill.source !== 'simulation' &&
        check?.problem && (
          <div className="recoveryInfo">
            <div>
              <strong>
                Did you place the object despite a tracking error?
              </strong>
              <span>
                Estimate its path in a separate copy. The original stays intact.
              </span>
            </div>
            <button
              disabled={!enabled || pending}
              onClick={() => void recover()}
            >
              {pending ? 'Checking…' : 'Recover pick'}
            </button>
          </div>
        )
      )}
      {tab === 'policy' && track?.frames.some((f) => f.missMm != null) && (
        <div className="jawTimes">
          {track.frames.map(
            (f, i) =>
              f.missMm != null && (
                <button
                  key={i}
                  onClick={() => {
                    player.play(false)
                    player.seek((i + 1) / track.frames.length)
                  }}
                >
                  Miss · {f.missMm} mm
                </button>
              ),
          )}
        </div>
      )}
      {track &&
        tab === 'taught' &&
        check?.closeTime != null &&
        check.releaseTime != null && (
          <div className="jawTimes">
            <button
              onClick={() => {
                player.play(false)
                player.seek(
                  (track.frames[(check.closeIndex ?? 0) - 1]?.time ??
                    check.closeTime!) / player.seconds,
                )
              }}
            >
              Close · {check.closeTime.toFixed(1)} s
            </button>
            <button
              onClick={() => {
                player.play(false)
                player.seek(
                  (track.frames[(check.releaseIndex ?? 0) - 1]?.time ??
                    check.releaseTime!) / player.seconds,
                )
              }}
            >
              Release · {check.releaseTime.toFixed(1)} s
            </button>
          </div>
        )}
    </section>
  )
}
