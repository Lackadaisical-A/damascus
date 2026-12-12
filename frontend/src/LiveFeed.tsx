import {
  useEffect,
  useRef,
  useState,
  type ComponentPropsWithoutRef,
} from 'react'
import type { Mode } from './config'
import { CameraFrames } from './frames'

type Props = Omit<ComponentPropsWithoutRef<'img'>, 'src'> & {
  mode: Mode
  onLive?: (live: boolean) => void
  teaching?: boolean
}

// A detached multipart <img> can retain its last frame when reused for
// selection. Give each view one cancellable stream and expire stalled images.
export default function LiveFeed({ mode, onLive, teaching, ...props }: Props) {
  const image = useRef<HTMLImageElement>(null)
  const [received, setReceived] = useState('')
  const [attempt, retry] = useState(0)
  useEffect(() => {
    const img = image.current!
    const controller = new AbortController()
    const { signal } = controller
    let current = '',
      timer = 0,
      failed = false,
      loading = false
    const expire = () => {
      if (failed || signal.aborted) return
      failed = true
      controller.abort()
      img.removeAttribute('src')
      setReceived('')
      onLive?.(false)
      clearTimeout(timer)
      timer = window.setTimeout(() => retry((n) => n + 1), 300)
    }
    const watch = () => {
      clearTimeout(timer)
      timer = window.setTimeout(expire, 1200)
    }
    const read = async () => {
      watch()
      const response = await fetch(
        '/api/view/' + mode + '?stream=' + crypto.randomUUID(),
        { cache: 'no-store', signal },
      )
      if (!response.ok || !response.body) throw Error('Camera unavailable')
      const reader = response.body.getReader()
      const frames = new CameraFrames()
      while (!signal.aborted) {
        const { done, value } = await reader.read()
        if (done || signal.aborted) break
        const bytes = frames.push(value)
        if (!bytes || loading) continue
        const next = URL.createObjectURL(
          new Blob([bytes], { type: 'image/jpeg' }),
        )
        loading = true
        img.onload = () => {
          if (signal.aborted) return
          loading = false
          watch()
          setReceived(new Date().toTimeString().slice(0, 8))
          onLive?.(true)
        }
        img.onerror = expire
        img.src = next
        if (current) URL.revokeObjectURL(current)
        current = next
      }
      expire()
    }
    const resume = () => {
      if (!document.hidden) expire()
    }
    document.addEventListener('visibilitychange', resume)
    read().catch(expire)
    return () => {
      document.removeEventListener('visibilitychange', resume)
      controller.abort()
      clearTimeout(timer)
      img.onload = img.onerror = null
      if (current) URL.revokeObjectURL(current)
    }
  }, [mode, attempt, onLive])
  return (
    <>
      <img {...props} ref={image} hidden={!received} />
      <div className="hud topLeft">
        <i className={'dot ' + (teaching ? 'red' : '')} />
        {received
          ? (teaching ? 'TEACHING' : 'LIVE') + ' · ' + received
          : 'Connecting camera…'}
      </div>
    </>
  )
}
