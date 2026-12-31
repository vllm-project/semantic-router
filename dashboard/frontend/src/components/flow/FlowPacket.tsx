import { motion, useSpring, type MotionValue } from 'framer-motion'

const TRAIL = [
  { stiffness: 900, damping: 60, scale: 0.72, opacity: 0.42 },
  { stiffness: 520, damping: 48, scale: 0.52, opacity: 0.26 },
  { stiffness: 300, damping: 40, scale: 0.36, opacity: 0.14 },
] as const

function Ghost({
  x,
  y,
  radius,
  color,
  opacity,
  index,
}: {
  x: MotionValue<number>
  y: MotionValue<number>
  radius: number
  color: string
  opacity: MotionValue<number>
  index: number
}) {
  const spec = TRAIL[index]
  const cx = useSpring(x, { stiffness: spec.stiffness, damping: spec.damping })
  const cy = useSpring(y, { stiffness: spec.stiffness, damping: spec.damping })
  return (
    <motion.circle
      cx={cx}
      cy={cy}
      r={radius * spec.scale}
      fill={color}
      style={{ opacity }}
      fillOpacity={spec.opacity}
    />
  )
}

/**
 * A packet travelling a flow in SVG: a bright core in a soft halo, with a short
 * comet trail that springs after it. Its position and visibility are motion
 * values, so it moves every frame without rendering React.
 */
export default function FlowPacket({
  x,
  y,
  opacity,
  color = 'var(--primary)',
  radius = 5,
  trail = true,
}: {
  x: MotionValue<number>
  y: MotionValue<number>
  opacity: MotionValue<number>
  color?: string
  radius?: number
  trail?: boolean
}) {
  return (
    <g aria-hidden="true" pointerEvents="none">
      {trail
        ? TRAIL.map((_, index) => (
            <Ghost
              key={index}
              x={x}
              y={y}
              radius={radius}
              color={color}
              opacity={opacity}
              index={index}
            />
          ))
        : null}
      <motion.circle
        cx={x}
        cy={y}
        r={radius * 3}
        fill={color}
        fillOpacity={0.16}
        style={{ opacity }}
      />
      <motion.circle
        cx={x}
        cy={y}
        r={radius * 1.7}
        fill={color}
        fillOpacity={0.28}
        style={{ opacity }}
      />
      <motion.circle
        cx={x}
        cy={y}
        r={radius}
        fill={color}
        stroke="var(--surface)"
        strokeWidth={1.5}
        style={{ opacity }}
      />
    </g>
  )
}
