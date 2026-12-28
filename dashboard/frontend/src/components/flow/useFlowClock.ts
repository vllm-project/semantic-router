import { useCallback, useEffect, useRef } from 'react'
import { useMotionValue, type MotionValue } from 'framer-motion'

export interface FlowClock {
  /** Playback time in ms of the current segment, at 1×. Animations read it without re-rendering React. */
  time: MotionValue<number>
  seek: (ms: number) => void
}

/**
 * A playback clock on one animation frame loop: while `playing`, it advances
 * `time` by the frame's real time times `speed`, and calls `onEnd` once it
 * reaches `duration`. A hidden tab's long frame counts as one short one, so
 * nothing jumps when the page comes back.
 */
export function useFlowClock({
  duration,
  playing,
  speed,
  onEnd,
}: {
  duration: number
  playing: boolean
  speed: number
  onEnd: () => void
}): FlowClock {
  const time = useMotionValue(0)
  const ended = useRef(onEnd)
  useEffect(() => {
    ended.current = onEnd
  }, [onEnd])

  useEffect(() => {
    if (!playing) return undefined
    let frame = 0
    let last: number | undefined
    const tick = (now: number) => {
      const step = last === undefined ? 0 : Math.min(now - last, 64)
      last = now
      const next = time.get() + step * speed
      if (next >= duration) {
        time.set(duration)
        ended.current()
        return
      }
      time.set(next)
      frame = window.requestAnimationFrame(tick)
    }
    frame = window.requestAnimationFrame(tick)
    return () => window.cancelAnimationFrame(frame)
  }, [playing, speed, duration, time])

  const seek = useCallback(
    (ms: number) => time.set(Math.max(0, Math.min(ms, duration))),
    [duration, time],
  )
  return { time, seek }
}
