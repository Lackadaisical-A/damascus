import { useEffect, useRef, useState } from 'react'
import { Hand } from 'lucide-react'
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
  const timer = useRef<number | undefined>(undefined)
  const active = s.transferActive
  const status = active ? s.transferFeedback : null
  const stale = !online || (!active && (expired || s.revision !== revision))
  const ready =
    clear && !stale && s.changeable && s.stableTargets && s.arm && s.registered

  function release() {
    if (timer.current === undefined) return
    window.clearInterval(timer.current)
    timer.current = undefined
    send('transfer_end', { token })
  }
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
  }, [token])
  useEffect(() => {
    if (stale) release()
  }, [stale])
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
          {status.jawLoad != null && ` · Jaw load ${(status.jawLoad / 10).toFixed(1)}%`}
        </strong>
      )}
      <span>
        Planned table clearance {gap} mm · Check the whole sweep, including the
        starting move. Release to hold. Stop cuts torque and can drop the arm.
      </span>
      <label>
        <input
          type="checkbox"
          checked={clear}
          disabled={stale || active}
          onChange={(e) => confirm(e.target.checked)}
        />
        Empty jaws, rail secured, everyone clear. I’m at the power switch.
        {stack && ' Allow a firmer rim pinch, joint corrections, up to 3 mm of centering and one checked retry within 20 mm of the original ring while held.'}
        {feedback && ' Allow live adjustments and one retry while held.'}
      </label>
      <button
        className="holdRun"
        data-active={!!active}
        disabled={!ready && !active}
        onPointerDown={(e) => {
          if (
            !ready ||
            document.hidden ||
            !e.isPrimary ||
            e.button !== 0 ||
            !e.nativeEvent.isTrusted ||
            timer.current !== undefined
          )
            return
          e.currentTarget.setPointerCapture(e.pointerId)
          send('transfer_begin', { token, clear })
          timer.current = window.setInterval(() => {
            if (document.hidden || !document.hasFocus()) release()
            else send('transfer_watch', { token })
          }, 65)
        }}
        onPointerUp={release}
        onLostPointerCapture={release}
        onPointerCancel={release}
        onContextMenu={(e) => e.preventDefault()}
      >
        <Hand size={17} />
        {active
          ? s.remaining > 0
            ? 'Starting in ' + Math.ceil(s.remaining) + ' s · Release to cancel'
            : s.message
          : stale
            ? 'Check real path again'
            : 'Hold to run on SO-101'}
      </button>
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
