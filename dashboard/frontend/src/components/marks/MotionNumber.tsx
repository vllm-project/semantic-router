import { useEffect } from 'react'
import { animate, motion, useMotionValue, useReducedMotion, useTransform } from 'framer-motion'

import { cn } from '../../ui'

export const EASE_OUT = [0.16, 1, 0.3, 1] as const

/**
 * A number that counts to each new value, and settles on it exactly. With
 * reduced motion it shows the value at once.
 */
export function MotionNumber({
  value,
  format,
  className,
}: {
  value: number
  format: (value: number) => string
  className?: string
}) {
  const reduced = useReducedMotion()
  const current = useMotionValue(reduced ? value : 0)
  const text = useTransform(current, (latest) => format(latest))
  useEffect(() => {
    if (reduced) {
      current.set(value)
      return
    }
    const controls = animate(current, value, { duration: 0.9, ease: EASE_OUT })
    return () => controls.stop()
  }, [current, value, reduced])
  return <motion.span className={cn('tabular-nums', className)}>{text}</motion.span>
}
