import { useMemo } from 'react'
import { motion, useTransform, type MotionValue } from 'framer-motion'
import { EyeOff } from 'lucide-react'

import FlowPacket from '../components/flow/FlowPacket'
import { cn } from '../ui'

import {
  STAGE_IDS,
  STAGE_TITLES,
  type ReplayStage,
  type ReplayStages,
  type StageId,
} from './insightsSessionReplayModel'
import type { Schedule } from './insightsSessionReplaySchedule'
import {
  LABEL_HEIGHT,
  LABEL_TOP,
  LINE_Y,
  STAGE_ICONS,
  STATION_RADIUS as RADIUS,
  TONE_COLOR,
  pipelineLayout,
  pointAlong,
  satellitesOf,
  stageTimeText,
  type Point,
  type SatelliteDot,
} from './insightsSessionReplayVisuals'
import { useElementWidth } from './useElementWidth'

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2)
const clamp = (value: number) => Math.max(0, Math.min(1, value))

/** How far along `[start, end]` the time is, eased; a zero-length span jumps at its start. */
function spanProgress(t: number, start: number, end: number): number {
  return end > start ? ease(clamp((t - start) / (end - start))) : t >= start ? 1 : 0
}

function pathOf(points: Point[]): string {
  return points
    .map(([x, y], index) => `${index ? 'L' : 'M'}${x.toFixed(1)} ${y.toFixed(1)}`)
    .join(' ')
}

function Edge({
  points,
  time,
  start,
  end,
}: {
  points: Point[]
  time: MotionValue<number>
  start: number
  end: number
}) {
  const progress = useTransform(time, (t) => spanProgress(t, start, end))
  const d = pathOf(points)
  return (
    <g>
      <path
        d={d}
        fill="none"
        stroke="var(--border-strong)"
        strokeWidth={2}
        strokeLinejoin="round"
      />
      <motion.path
        d={d}
        fill="none"
        stroke="url(#replay-flow-gradient)"
        strokeWidth={2.75}
        strokeLinecap="round"
        strokeLinejoin="round"
        style={{ pathLength: progress }}
      />
    </g>
  )
}

type StationStatus = 'pending' | 'active' | 'done'

function Satellite({
  dot,
  index,
  count,
  point,
  dwell,
  reduced,
}: {
  dot: SatelliteDot
  index: number
  count: number
  point: Point
  dwell: MotionValue<number>
  reduced: boolean
}) {
  const angle = ((-90 + (index - (count - 1) / 2) * 21) * Math.PI) / 180
  const reach = RADIUS + 12
  const cx = point[0] + Math.cos(angle) * reach
  const cy = point[1] + Math.sin(angle) * reach
  const at = (index + 0.5) / (count + 0.5)
  const opacity = useTransform(dwell, (progress) => (reduced || progress >= at ? 1 : 0))
  const scale = useTransform(dwell, (progress) =>
    reduced ? 1 : Math.min(1, Math.max(0, (progress - at) / 0.08)),
  )
  return (
    <motion.circle
      cx={cx}
      cy={cy}
      r={3.6}
      fill={dot.color}
      stroke="var(--surface)"
      strokeWidth={1.2}
      style={{ opacity, scale, transformOrigin: `${cx}px ${cy}px` }}
    >
      <title>{dot.label}</title>
    </motion.circle>
  )
}

function stationStatus(index: number, current: number, arrived: boolean): StationStatus {
  if (index < current) return 'done'
  return index === current && arrived ? 'active' : 'pending'
}

function passedThrough(stage: ReplayStage | undefined): boolean {
  return stage?.state === 'skipped' || stage?.state === 'unrecorded' || stage?.state === 'hidden'
}

function Station({
  stage,
  id,
  point,
  status,
  focused,
  time,
  arrive,
  end,
  reduced,
}: {
  stage: ReplayStage | undefined
  id: StageId
  point: Point
  status: StationStatus
  focused: boolean
  time: MotionValue<number>
  arrive: number
  end: number
  reduced: boolean
}) {
  const dwell = useTransform(time, (t) => clamp((t - arrive) / Math.max(1, end - arrive)))
  const dots = satellitesOf(stage)
  const Icon = stage?.state === 'hidden' ? EyeOff : STAGE_ICONS[id]
  const passed = passedThrough(stage)
  const color =
    stage && !passed && status !== 'pending' ? TONE_COLOR[stage.tone] : 'var(--border-strong)'
  const [cx, cy] = point
  return (
    <g
      data-stage={id}
      data-status={status}
      data-state={stage?.state ?? 'loading'}
      aria-hidden="true"
    >
      {status === 'active' && !passed && !reduced ? (
        <circle cx={cx} cy={cy} r={RADIUS + 8} fill={color} fillOpacity={0.12}>
          <animate
            attributeName="r"
            values={`${RADIUS + 4};${RADIUS + 13};${RADIUS + 4}`}
            dur="1.6s"
            repeatCount="indefinite"
          />
          <animate
            attributeName="fill-opacity"
            values="0.2;0.03;0.2"
            dur="1.6s"
            repeatCount="indefinite"
          />
        </circle>
      ) : null}
      <circle
        cx={cx}
        cy={cy}
        r={RADIUS + 3}
        fill="var(--surface)"
        stroke={focused ? 'var(--primary)' : color}
        strokeWidth={focused ? 2.5 : status === 'pending' ? 1.5 : 2}
        strokeDasharray={
          stage?.state === 'skipped' ? '4 4' : stage?.state === 'unrecorded' ? '1.5 4' : undefined
        }
        strokeLinecap="round"
      />
      <circle
        cx={cx}
        cy={cy}
        r={RADIUS - 2}
        fill={status === 'pending' || passed ? 'var(--muted)' : color}
        fillOpacity={status === 'pending' || passed ? 1 : status === 'active' ? 0.22 : 0.13}
      />
      {!passed && status !== 'pending' ? (
        <motion.circle
          cx={cx}
          cy={cy}
          r={RADIUS + 3}
          fill="none"
          stroke={color}
          strokeWidth={3}
          strokeLinecap="round"
          transform={`rotate(-90 ${cx} ${cy})`}
          style={{ pathLength: dwell }}
        />
      ) : null}
      <Icon
        x={cx - 9}
        y={cy - 9}
        width={18}
        height={18}
        strokeWidth={2}
        color={status === 'pending' || passed ? 'var(--subtle-foreground)' : color}
      />
      {status !== 'pending'
        ? dots.map((dot, index) => (
            <Satellite
              key={index}
              dot={dot}
              index={index}
              count={dots.length}
              point={point}
              dwell={dwell}
              reduced={reduced}
            />
          ))
        : null}
    </g>
  )
}

/**
 * The request's way through the Router as a line of stations: a packet
 * travels to each stage and dwells there for its share of the request's
 * replay, the station's ring filling as it does. Stations the Router skipped
 * are dashed and passed straight through.
 */
export default function InsightsSessionReplayPipeline({
  stages,
  schedule,
  time,
  stageIndex,
  arrived,
  focus,
  onFocus,
  reduced,
}: {
  stages: ReplayStages | undefined
  schedule: Schedule
  time: MotionValue<number>
  stageIndex: number
  /** The packet has reached stage `stageIndex`, rather than being on its way to it. */
  arrived: boolean
  focus: StageId | null
  onFocus: (id: StageId) => void
  reduced: boolean
}) {
  const [ref, width] = useElementWidth<HTMLDivElement>(1080)
  const layout = useMemo(() => pipelineLayout(width), [width])
  const exitEdge = layout.edges[layout.edges.length - 1]

  const position = (t: number): Point => {
    for (const step of schedule.steps) {
      if (t < step.arrive)
        return pointAlong(layout.edges[step.index], spanProgress(t, step.start, step.arrive))
      if (t < step.end) return layout.stations[step.index]
    }
    return pointAlong(exitEdge, spanProgress(t, schedule.exit, schedule.duration))
  }
  const x = useTransform(time, (t) => position(t)[0])
  const y = useTransform(time, (t) => position(t)[1])
  const opacity = useTransform(time, (t) => {
    if (reduced) return 0
    const first = schedule.steps[0]
    const fadeIn = clamp((t - first.start) / Math.max(1, (first.arrive - first.start) * 0.4))
    const fadeOut = 1 - clamp((t - schedule.exit) / Math.max(1, schedule.duration - schedule.exit))
    return Math.min(fadeIn, fadeOut)
  })

  return (
    <div ref={ref} className="relative w-full select-none" style={{ height: layout.height }}>
      <svg
        width={layout.width}
        height={layout.height}
        className="absolute inset-0 overflow-visible"
        aria-hidden="true"
      >
        <defs>
          <linearGradient
            id="replay-flow-gradient"
            gradientUnits="userSpaceOnUse"
            x1={0}
            x2={layout.width}
            y1={0}
            y2={0}
          >
            <stop offset="0%" stopColor="var(--chart-1)" />
            <stop offset="100%" stopColor="var(--chart-3)" />
          </linearGradient>
        </defs>
        {layout.edges.map((points, index) => {
          const step = schedule.steps[index]
          return (
            <Edge
              key={index}
              points={points}
              time={time}
              start={step ? step.start : schedule.exit}
              end={step ? step.arrive : schedule.duration}
            />
          )
        })}
        <FlowPacket
          x={x}
          y={y}
          opacity={opacity}
          color="var(--primary)"
          radius={5.5}
          trail={!reduced}
        />
        {STAGE_IDS.map((id, index) => (
          <Station
            key={id}
            id={id}
            stage={stages?.[id]}
            point={layout.stations[index]}
            status={stationStatus(index, stageIndex, arrived)}
            focused={focus === id}
            time={time}
            arrive={schedule.steps[index].arrive}
            end={schedule.steps[index].end}
            reduced={reduced}
          />
        ))}
      </svg>
      <div role="group" aria-label="Stages of the request in the Router">
        {STAGE_IDS.map((id, index) => {
          const stage = stages?.[id]
          const [cx, cy] = layout.stations[index]
          const status = stationStatus(index, stageIndex, arrived)
          const label = stageTimeText(stage)
          return (
            <button
              key={id}
              type="button"
              onClick={() => onFocus(id)}
              aria-pressed={focus === id}
              aria-current={status === 'active' ? 'step' : undefined}
              aria-label={`${STAGE_TITLES[id]}: ${stage?.headline ?? 'loading'}${label ? `, ${label}` : ''}`}
              data-stage-label={id}
              className={cn(
                'absolute flex flex-col items-center gap-0.5 rounded-xl px-1.5 pb-1.5 text-center transition-[opacity,box-shadow] duration-300 focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/40',
                status === 'pending' ? 'opacity-50 hover:opacity-80' : 'opacity-100',
                focus === id ? 'ring-1 ring-primary/50' : 'hover:ring-1 hover:ring-border-strong',
              )}
              style={{
                left: cx - layout.slot / 2 + 4,
                width: layout.slot - 8,
                top: cy - RADIUS - 6,
                height: LABEL_TOP - LINE_Y + RADIUS + 6 + LABEL_HEIGHT,
                paddingTop: LABEL_TOP - LINE_Y + RADIUS + 6,
              }}
            >
              <span className="text-[12px] font-semibold leading-4 text-foreground">
                {STAGE_TITLES[id]}
              </span>
              <span
                className={cn(
                  'line-clamp-2 min-h-[30px] text-[11.5px] leading-[15px]',
                  passedThrough(stage) ? 'italic text-subtle-foreground' : 'text-muted-foreground',
                )}
              >
                {stage?.headline ?? '…'}
              </span>
              {label ? (
                <span
                  className={cn(
                    'mt-0.5 rounded-full px-1.5 font-mono text-[10.5px] leading-4 tabular-nums',
                    stage?.timing === 'recorded'
                      ? 'bg-secondary text-secondary-foreground'
                      : 'text-subtle-foreground',
                  )}
                >
                  {label}
                </span>
              ) : null}
            </button>
          )
        })}
      </div>
    </div>
  )
}
