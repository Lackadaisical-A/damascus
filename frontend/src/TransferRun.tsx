import { useEffect, useState } from 'react'
import { Hand, Pause, Play } from 'lucide-react'
import { runWatch } from './runWatch'
import type { Snapshot } from './config'

type Props = {
  token: string
  revision: number
  station: Snapshot
  online: boolean
  gap?: number
  feedback: boolean
  stack?: boolean
  width?: number
  send: (action: string, data?: object) => void
}

export default function TransferRun({
  token,
  revision,
  station: s,
  online,
  send,
  gap,
  feedback,
  stack,
  width,
}: Props) {
  const [clear, confirm] = useState(false)
  const [expired, expire] = useState(false)
  // TransferRun is keyed by its single-use token. A click starts the ring
  // sequence, while other transfers require continuous pointer capture.
  const [watch] = useState(() =>
    runWatch(send, token, () => !document.hidden && document.hasFocus()),
  )
  const active = s.transferActive
  const status = active ? s.transferFeedback : null
  const stale = !online || (!active && (expired || s.revision !== revision))
  const ready =
    clear && !stale && s.changeable && s.stableTargets && s.arm && s.registered

  const release = watch.end
  useEffect(() => {
    const timeout = window.setTimeout(() => expire(true), 85000)
    const hide = () => {
      if (document.hidden) release()
    }
    window.addEventListener('blur', release)
    window.addEventListener('pagehide', release)
    document.addEventListener('visibilitychange', hide)
    return () => {
      window.clearTimeout(timeout)
      window.removeEventListener('blur', release)
      window.removeEventListener('pagehide', release)
      document.removeEventListener('visibilitychange', hide)
      release()
    }
  }, [token, release])
  useEffect(() => {
    watch.update(!!active, !stale)
  }, [active, stale, watch])
  return (
    <>
      {feedback && (
        <div className="liftCheck" role="status">
          <strong>
            {status
              ? 'Attempt ' + status.attempt + ' of 2 · ' + status.queries + ' live queries'
              : 'Bottle Ø ' + width + ' mm · Live depth checks'}
          </strong>
          <span>
            {status?.lift === 'lifted'
              ? 'Lift confirmed · Checking the carry'
              : status?.lift === 'miss'
                ? 'Bottle still on table · Confirming the miss'
                : 'An off-center approach can back out and realign once before closing. One retry after a confirmed miss.'}
          </span>
        </div>
      )}
      {stack && status && (
        <strong role="status">
          Attempt {status.attempt} of 2 · {status.lift === 'miss'
            ? 'Ring on table, checking retry'
            : status.lift === 'lifted'
              ? 'Lift verified, tracking the peg'
              : 'Checking pickup'}
          {' · '}{status.queries} policy decisions
          {status.jawLoad != null && ` · Jaw load ${(status.jawLoad / 10).toFixed(1)}%`}
        </strong>
      )}
      <span>
        Planned table clearance {gap} mm · Check the whole sweep, including the
        starting move. {stack ? 'Keep this tab in focus. Pause or Esc holds the arm.' : 'Release to hold.'} Stop cuts torque and can drop the arm.
      </span>
      <label>
        <input
          type="checkbox"
          checked={clear}
          disabled={stale || active}
          onChange={(e) => confirm(e.target.checked)}
        />
        Empty jaws, rail secured, everyone clear. I’m at the power switch.
        {stack && ' Run once with a firm rim pinch, joint corrections, up to 3 mm of centering and one checked retry within 20 mm of the original ring.'}
        {feedback && ' Allow live adjustments and one retry while held.'}
      </label>
      <button
        className="holdRun"
        data-active={!!active}
        disabled={!ready && !active}
        onClick={stack ? (e) => {
          if (active || watch.pending) release()
          else if (ready && e.nativeEvent.isTrusted) watch.begin()
        } : undefined}
        onKeyDown={(e) => {
          if (e.repeat) e.preventDefault()
        }}
        onPointerDown={(e) => {
          if (
            stack ||
            !ready ||
            document.hidden ||
            !e.isPrimary ||
            e.button !== 0 ||
            !e.nativeEvent.isTrusted ||
            watch.pending
          )
            return
          e.currentTarget.setPointerCapture(e.pointerId)
          watch.begin()
        }}
        onPointerUp={stack ? undefined : release}
        onLostPointerCapture={stack ? undefined : release}
        onPointerCancel={stack ? undefined : release}
        onContextMenu={(e) => e.preventDefault()}
      >
        {stack ? active ? <Pause size={17} /> : <Play size={17} /> : <Hand size={17} />}
        {stack && active
          ? s.remaining > 0
            ? 'Cancel start · ' + Math.ceil(s.remaining) + ' s'
            : 'Pause run'
          : active
          ? s.remaining > 0
            ? 'Starting in ' + Math.ceil(s.remaining) + ' s · Release to cancel'
            : s.message
          : stale
            ? 'Check real path again'
            : stack ? 'Run once on SO-101' : 'Hold to run on SO-101'}
      </button>
      {stack && active && <span role="status">{s.message}</span>}
      {!active && ((s.notice && !(stack && s.arm && s.notice.startsWith('Connecting to the SO-101'))) || stale) && (
        <span role="status">
          {s.notice ||
            (s.revision !== revision
              ? s.message
              : 'Preview expired. Check the path again.')}
        </span>
      )}
    </>
  )
}
