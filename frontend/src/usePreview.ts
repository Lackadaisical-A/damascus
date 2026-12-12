import { useEffect, useRef, useState } from 'react'
import { duration, sampleScene, type Preview, type Snapshot } from './config'

export type Track = 'policy' | 'taught' | 'current'

function useTrack(
  id: string | undefined | null,
  track: Exclude<Track, 'current'>,
  attempt: number,
) {
  const [resource, update] = useState<{
    id: string
    data?: Preview
    error?: boolean
  }>()
  useEffect(() => {
    if (!id) {
      update(undefined)
      return
    }
    const controller = new AbortController()
    update({ id })
    fetch('/api/preview/' + id + '/' + track, {
      signal: controller.signal,
      cache: 'no-store',
    })
      .then(async (r) => {
        if (!r.ok) throw new Error()
        const data: Preview = await r.json()
        if (!data.frames?.length) throw new Error()
        if (!controller.signal.aborted) update({ id, data })
      })
      .catch(() => {
        if (!controller.signal.aborted) update({ id, error: true })
      })
    return () => controller.abort()
  }, [id, track, attempt])
  return id && id === resource?.id ? resource : undefined
}

export function usePreview(s?: Snapshot, suspended = false) {
  const [attempt, retry] = useState(0)
  const id = s?.previewId
  const ready = s?.phase === 'preview'
  const taught = useTrack(id, 'taught', attempt)
  const forecast = useTrack(ready ? id : null, 'policy', attempt)
  const policy = forecast?.data ?? s?.prediction
  const [track, select] = useState<Track>('policy')
  const active =
    track === 'policy' ? policy : track === 'taught' ? taught?.data : null
  const error =
    track === 'policy'
      ? forecast?.error
      : track === 'taught'
        ? taught?.error
        : false
  // Show the original take while the worker runs. Switch to the new result once.
  useEffect(() => {
    select(ready ? 'policy' : 'taught')
  }, [id, ready])
  const player = usePlayer(active, [id, ready, track].join('/'), suspended)
  return {
    ...player,
    policy,
    track,
    select,
    error,
    reload: () => retry((a) => a + 1),
  }
}

export function usePlayer(
  active: Preview | null | undefined,
  playbackKey: string,
  suspended = false,
) {
  const [fraction, setFraction] = useState(0)
  const position = useRef(0)
  function seek(value: number) {
    position.current = value
    setFraction(value)
  }
  const [playing, play] = useState(false)
  const [loop, setLoop] = useState(true)

  const available = !!active
  useEffect(() => {
    seek(0)
    play(available)
    setLoop(!active?.reason || active.reason === 'over_tray')
  }, [playbackKey, available, active?.reason])
  const seconds = active ? duration(active) : 0
  useEffect(() => {
    if (suspended || !playing || !seconds) return
    let start = performance.now(),
      base = position.current >= 1 ? 0 : position.current
    let handle = 0
    function tick(now: number) {
      const f = Math.max(0, (now - start) / (seconds * 1000)) + base
      seek(Math.min(1, f))
      if (f >= 1 && !loop) {
        play(false)
        return
      }
      if ((f - 1) * seconds >= 1.1) {
        start = now
        base = 0
      }
      handle = requestAnimationFrame(tick)
    }
    handle = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(handle)
  }, [playing, seconds, playbackKey, loop, suspended])

  return {
    active,
    playing,
    loop,
    setLoop,
    play,
    seek,
    fraction,
    seconds,
    scene: active ? sampleScene(active, fraction) : undefined,
  }
}
