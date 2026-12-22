import { useCallback, useEffect, useState } from 'react'

export const PLAYBACK_SPEEDS = [0.5, 1, 2, 4] as const
/** How long playback holds each turn at 1×. */
export const PLAYBACK_STEP_MS = 1400

export interface Playback {
  playing: boolean
  speed: number
  setSpeed: (speed: number) => void
  toggle: () => void
  pause: () => void
  /** Moves the selection by `delta` turns and pauses. */
  step: (delta: number) => void
}

/**
 * Steps the selected turn through the session. A turn chosen while it plays
 * becomes where it plays on from; it stops at the last turn, and playing
 * again from there starts over.
 */
export function usePlayback(
  count: number,
  selected: number | null,
  onSelect: (index: number) => void,
): Playback {
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const at = selected ?? 0

  useEffect(() => {
    if (!playing) return
    if (at >= count - 1) {
      setPlaying(false)
      return
    }
    const timer = window.setTimeout(() => onSelect(at + 1), PLAYBACK_STEP_MS / speed)
    return () => window.clearTimeout(timer)
  }, [playing, speed, at, count, onSelect])

  const pause = useCallback(() => setPlaying(false), [])
  const toggle = useCallback(() => {
    if (playing) {
      setPlaying(false)
      return
    }
    if (at >= count - 1) onSelect(0)
    setPlaying(count > 1)
  }, [playing, at, count, onSelect])
  const step = useCallback(
    (delta: number) => {
      setPlaying(false)
      onSelect(Math.max(0, Math.min(count - 1, at + delta)))
    },
    [at, count, onSelect],
  )
  return { playing, speed, setSpeed, toggle, pause, step }
}
