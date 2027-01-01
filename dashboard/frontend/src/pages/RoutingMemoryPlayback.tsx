import { Pause, Play, RotateCcw, SkipBack, SkipForward } from 'lucide-react'

import { Button, Segmented, cn } from '../ui'
import type { TurnTrace } from './routingMemoryTypes'
import { formatDuration } from './routingMemoryLayout'
import { PLAYBACK_SPEEDS, type Playback } from './routingMemoryPlayback'

/** Plays the session turn by turn: the timeline's selection and the decision below follow it. */
export default function RoutingMemoryPlayback({
  playback,
  turns,
  selected,
  onSelect,
}: {
  playback: Playback
  turns: TurnTrace[]
  selected: number | null
  onSelect: (index: number) => void
}) {
  const count = turns.length
  const at = selected ?? 0
  const atEnd = at >= count - 1
  const turn = turns[at]
  const progress = count > 1 ? (at / (count - 1)) * 100 : 100
  return (
    <div
      role="toolbar"
      aria-label="Session playback"
      className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-xl border border-border bg-surface-subtle/70 px-2.5 py-2"
    >
      <div className="flex items-center gap-1">
        <Button
          type="button"
          variant="ghost"
          size="icon-xs"
          aria-label="Previous turn"
          title="Previous turn (←)"
          disabled={at <= 0}
          onClick={() => playback.step(-1)}
        >
          <SkipBack aria-hidden="true" />
        </Button>
        <Button
          type="button"
          size="icon-sm"
          className="rounded-full shadow-sm"
          aria-label={
            playback.playing ? 'Pause playback' : atEnd ? 'Replay the session' : 'Play the session'
          }
          aria-pressed={playback.playing}
          title={playback.playing ? 'Pause (Space)' : 'Play (Space)'}
          disabled={count < 2}
          onClick={playback.toggle}
        >
          {playback.playing ? (
            <Pause aria-hidden="true" className="size-4" />
          ) : atEnd ? (
            <RotateCcw aria-hidden="true" className="size-4" />
          ) : (
            <Play aria-hidden="true" className="size-4 translate-x-px" />
          )}
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="icon-xs"
          aria-label="Next turn"
          title="Next turn (→)"
          disabled={atEnd}
          onClick={() => playback.step(1)}
        >
          <SkipForward aria-hidden="true" />
        </Button>
      </div>
      <Segmented
        aria-label="Playback speed"
        size="sm"
        value={String(playback.speed)}
        onValueChange={(value) => playback.setSpeed(Number(value))}
        options={PLAYBACK_SPEEDS.map((speed) => ({ value: String(speed), label: `${speed}×` }))}
      />
      <div className="flex min-w-48 flex-1 items-center gap-3">
        <div className="relative flex flex-1 items-center">
          <span
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 h-1.5 rounded-full bg-muted"
          />
          <span
            aria-hidden="true"
            className={cn(
              'pointer-events-none absolute inset-x-0 h-1.5 origin-left rounded-full bg-primary',
              playback.playing && 'transition-transform duration-300 ease-out',
            )}
            style={{ transform: `scaleX(${progress / 100})` }}
          />
          <input
            type="range"
            min={1}
            max={Math.max(count, 1)}
            step={1}
            value={at + 1}
            aria-label="Turn"
            aria-valuetext={`Turn ${turn?.turn ?? at + 1} of ${count}`}
            onChange={(event) => onSelect(Number(event.target.value) - 1)}
            className="relative h-5 w-full cursor-pointer appearance-none bg-transparent accent-primary focus-visible:outline-none [&::-moz-range-thumb]:size-3.5 [&::-moz-range-thumb]:rounded-full [&::-moz-range-thumb]:border-2 [&::-moz-range-thumb]:border-primary [&::-moz-range-thumb]:bg-card [&::-webkit-slider-thumb]:size-3.5 [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:border-2 [&::-webkit-slider-thumb]:border-primary [&::-webkit-slider-thumb]:bg-card [&::-webkit-slider-thumb]:shadow-sm focus-visible:[&::-webkit-slider-thumb]:ring-2 focus-visible:[&::-webkit-slider-thumb]:ring-ring"
          />
        </div>
        <span className="shrink-0 font-mono text-xs tabular-nums text-foreground" aria-live="off">
          Turn {turn?.turn ?? at + 1}
          <span className="text-muted-foreground"> / {count}</span>
        </span>
        {turn ? (
          <span className="hidden shrink-0 text-xs text-muted-foreground lg:inline">
            {new Date(turn.at).toLocaleTimeString()} · after {formatDuration(turn.gap_s)}
          </span>
        ) : null}
      </div>
    </div>
  )
}
