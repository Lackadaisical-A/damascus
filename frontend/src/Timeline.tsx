import { Pause, Play, Repeat, RotateCcw } from 'lucide-react'
import type { usePlayer } from './usePreview'
export function clock(seconds: number) {
  return [Math.floor(seconds / 60), Math.floor(seconds % 60)]
    .map((t) => String(t).padStart(2, '0'))
    .join(':')
}

export default function Timeline({
  player,
  taught,
}: {
  player: ReturnType<typeof usePlayer>
  taught: boolean
}) {
  const {
    active,
    scene: playback,
    fraction,
    playing,
    play,
    seek,
    seconds,
    loop,
    setLoop,
  } = player
  if (!active || !playback) return null
  const playLabel = playing
    ? 'Pause preview'
    : fraction === 1
      ? 'Replay preview'
      : 'Play preview'

  return (
    <div className="scrub">
      <button
        className="icon"
        aria-label={playLabel}
        title={playLabel}
        onClick={() => play(!playing)}
      >
        {playing ? <Pause /> : fraction === 1 ? <RotateCcw /> : <Play />}
      </button>
      <input
        type="range"
        min="0"
        max="1"
        step="0.001"
        aria-label="Preview timeline"
        value={fraction}
        onChange={(e) => {
          play(false)
          seek(e.target.valueAsNumber)
        }}
      />
      <span>
        {taught
          ? clock(seconds * fraction) + ' / ' + clock(seconds)
          : playback.index + ' / ' + active.frames.length}
      </span>
      <button
        className="icon loop"
        aria-label="Loop preview"
        title="Loop preview"
        aria-pressed={loop}
        onClick={() => setLoop(!loop)}
      >
        <Repeat />
      </button>
    </div>
  )
}
