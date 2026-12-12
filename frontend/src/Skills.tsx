import { useEffect, useRef, useState } from 'react'
import {
  Archive,
  Check,
  Hand,
  Library,
  LoaderCircle,
  Pencil,
  Play,
  Radio,
  Box,
  X,
} from 'lucide-react'
import { outcome, type Preview, type Snapshot, type Workspace } from './config'
import { usePlayer } from './usePreview'
import Timeline, { clock } from './Timeline'
import Scene from './Scene'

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

type Props = { station: Snapshot; online: boolean; close: () => void }
export default function Skills({ station, online, close }: Props) {
  const [catalog, set] = useState<Catalog>()
  const [selected, select] = useState(station.savedSkill?.id)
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
  }, [retry, station.savedSkill?.id, station.phase])
  const skill =
    catalog?.skills.find((k) => k.id === selected) ?? catalog?.skills[0]
  const update = (item: Skill) =>
    set(
      (c) =>
        c && {
          ...c,
          skills: c.skills.map((x) => (x.id === item.id ? item : x)),
        },
    )
  return (
    <div className="backdrop" onClick={close}>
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
            Saved skills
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
              update={update}
              station={station}
              online={online}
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
  online,
  update,
}: {
  skill: Skill
  station: Snapshot
  online: boolean
  update: (item: Skill) => void
}) {
  const [title, edit] = useState<string | null>(null)
  const [tab, select] = useState<'taught' | 'policy'>(
    skill.hasDemo ? 'taught' : 'policy',
  )
  const [track, setTrack] = useState<Preview>()
  const [live, setLive] = useState(false)
  const [running, run] = useState(false)
  const [pending, setPending] = useState(false)
  const [error, report] = useState('')
  const [version, refresh] = useState(0)
  const job = useRef<AbortController | null>(null)
  const loading = useRef<AbortController | null>(null)
  const player = usePlayer(track, tab + version, running)
  const { scene } = player
  const base = '/' + skill.id + '/'
  const enabled =
    online &&
    s.policy &&
    s.changeable &&
    ['idle', 'preview', 'stopped', 'error'].includes(s.phase) &&
    !running &&
    skill.compatible
  const canLive =
    enabled && s.mode === 'hardware' && s.arm && s.stableTargets && s.registered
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
        if (!c.signal.aborted) setTrack(p)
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
  async function predict(fromLive: boolean) {
    const c = new AbortController()
    loading.current?.abort()
    job.current = c
    report('')
    run(true)
    try {
      const p = await request<Preview>(base + 'predict?live=' + fromLive, {
        method: 'POST',
        signal: c.signal,
      })
      if (!c.signal.aborted) {
        if (!fromLive) update({ ...skill, hasPolicy: true })
        select('policy')
        setLive(fromLive)
        setTrack(p)
        refresh((n) => n + 1)
      }
    } catch (e) {
      if (!c.signal.aborted) report((e as Error).message)
    } finally {
      run(false)
    }
  }
  return (
    <section className="skillView">
      {title === null ? (
        <div className="skillName">
          <h3>{skill.title}</h3>
          <button
            className="icon"
            title="Rename"
            aria-label="Rename skill"
            onClick={() => edit(skill.title)}
            disabled={running}
          >
            <Pencil />
          </button>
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
      <div className="savedTwin">
        <div className="savedScene">
          {track && scene ? (
            <Scene
              twin
              reviewing
              floor={live ? s.floor : skill.floor}
              workspace={live ? s.workspace : skill.workspace}
              pose={scene.pose}
              prediction={track}
              points={scene.points}
              cursor={scene.index}
              reset={0}
            />
          ) : (
            !error && <LoaderCircle className="spin" />
          )}
          {running && (
            <div className="skillBusy">
              <LoaderCircle className="spin" />
              Predicting on the twin…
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
              disabled={running}
              onClick={() => show('taught')}
            >
              Taught
            </button>
          )}
          {(skill.hasPolicy || live) && (
            <button
              aria-pressed={tab === 'policy'}
              disabled={running || !skill.hasPolicy}
              onClick={() => show('policy')}
            >
              Policy
            </button>
          )}
        </div>
        {skill.hasDemo && (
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
          (!skill.hasDemo
            ? 'This entry has a saved prediction only. Teach the task again to create a reusable skill.'
            : !skill.compatible
              ? 'Saved with a different model version. Playback is available.'
              : tab === 'policy' && track
                ? (live ? 'Live start · ' : 'Simulated · ') + outcome(track)
                : 'Predict runs this example on the digital twin. The real arm stays untouched.')}
      </p>
    </section>
  )
}
