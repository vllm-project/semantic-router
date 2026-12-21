// How a request's replay is paced: the packet travels to each stage and
// dwells there in proportion to the stage's recorded time, on a log scale so a
// 0.2 ms keyword match and a 40 s upstream call both read. A stage with no
// recorded time dwells a nominal while, and one the Router skipped is passed
// through.

import {
  STAGE_IDS,
  type ReplayStage,
  type ReplayStages,
  type StageId,
} from './insightsSessionReplayModel'

export const TRAVEL_MS = 300
export const SKIP_MS = 160
export const NOMINAL_MS = 520
export const HOLD_MS = 700
const MIN_DWELL_MS = 360
const MAX_DWELL_MS = 2600
const REDUCED_DWELL_MS = 700

/** How long the packet stays at a stage at 1×. */
export function dwellFor(stage: ReplayStage | undefined, reduced = false): number {
  if (reduced)
    return stage?.state === 'skipped' || stage?.state === 'hidden' ? 300 : REDUCED_DWELL_MS
  if (!stage) return NOMINAL_MS
  if (stage.state === 'skipped' || stage.state === 'hidden') return SKIP_MS
  if (stage.ms === undefined) return stage.state === 'unrecorded' ? SKIP_MS * 2 : NOMINAL_MS
  const scaled = MIN_DWELL_MS + 520 * Math.log10(1 + Math.max(0, stage.ms) / 4)
  return Math.round(Math.min(MAX_DWELL_MS, Math.max(MIN_DWELL_MS, scaled)))
}

export interface ScheduleStep {
  id: StageId
  index: number
  /** When the packet leaves for the stage, arrives at it, and leaves it, in ms from the request's start. */
  start: number
  arrive: number
  end: number
  skipped: boolean
}

export interface Schedule {
  steps: ScheduleStep[]
  /** When the packet leaves the last stage, and when the request's replay ends. */
  exit: number
  duration: number
}

export function buildSchedule(stages: ReplayStages | undefined, reduced = false): Schedule {
  const travel = reduced ? 0 : TRAVEL_MS
  let time = 0
  const steps = STAGE_IDS.map((id, index): ScheduleStep => {
    const stage = stages?.[id]
    const start = time
    const arrive = start + travel
    time = arrive + dwellFor(stage, reduced)
    return {
      id,
      index,
      start,
      arrive,
      end: time,
      skipped: stage?.state === 'skipped' || stage?.state === 'hidden',
    }
  })
  return { steps, exit: time, duration: time + travel + (reduced ? 300 : HOLD_MS) }
}

export type PacketPhase =
  | { kind: 'travel'; to: number; progress: number }
  | { kind: 'dwell'; at: number; progress: number }
  | { kind: 'exit'; progress: number }

/** Where the packet is at `time`: on its way to a stage, at one, or leaving the last. */
export function phaseAt(schedule: Schedule, time: number): PacketPhase {
  for (const step of schedule.steps) {
    if (time < step.arrive) {
      const span = step.arrive - step.start
      return {
        kind: 'travel',
        to: step.index,
        progress: span > 0 ? Math.max(0, (time - step.start) / span) : 1,
      }
    }
    if (time < step.end) {
      return {
        kind: 'dwell',
        at: step.index,
        progress: (time - step.arrive) / (step.end - step.arrive),
      }
    }
  }
  const span = schedule.duration - schedule.exit
  return { kind: 'exit', progress: span > 0 ? Math.min(1, (time - schedule.exit) / span) : 1 }
}

/** The stage the packet is at or on its way to; the stage count once it has left the last. */
export function stageIndexAt(schedule: Schedule, time: number): number {
  const phase = phaseAt(schedule, time)
  if (phase.kind === 'exit') return schedule.steps.length
  return phase.kind === 'travel' ? phase.to : phase.at
}

/** The time the packet arrives at stage `index`. */
export function arriveAt(schedule: Schedule, index: number): number {
  const step = schedule.steps[Math.max(0, Math.min(index, schedule.steps.length - 1))]
  return step.arrive
}

/**
 * The time a paused replay shows stage `index` at: the end of its dwell, its
 * ring full and every answer and attempt on its rim.
 */
export function settleAt(schedule: Schedule, index: number): number {
  const step = schedule.steps[Math.max(0, Math.min(index, schedule.steps.length - 1))]
  return Math.max(step.arrive, step.end - 1)
}

/**
 * The stage a step of `delta` from `time` lands on, or null when it leaves
 * the request: forward past the last stage, back before the first.
 */
export function stepStage(schedule: Schedule, time: number, delta: number): number | null {
  const next = Math.min(stageIndexAt(schedule, time), schedule.steps.length) + delta
  return next >= 0 && next < schedule.steps.length ? next : null
}
