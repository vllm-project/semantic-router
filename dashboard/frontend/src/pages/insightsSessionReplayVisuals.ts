import {
  Database,
  DatabaseBackup,
  Inbox,
  Radar,
  Scale,
  Send,
  Split,
  Target,
  type LucideIcon,
} from 'lucide-react'

import { formatLatency } from './insightsDisplayFormat'
import {
  STAGE_IDS,
  type ReplayRequest,
  type ReplayStage,
  type StageId,
  type StageTone,
} from './insightsSessionReplayModel'

export const STAGE_ICONS: Record<StageId, LucideIcon> = {
  memory: Database,
  signals: Radar,
  decision: Split,
  policy: Scale,
  selection: Target,
  upstream: Send,
  response: Inbox,
  update: DatabaseBackup,
}

export const TONE_COLOR: Record<StageTone, string> = {
  neutral: 'var(--chart-1)',
  positive: 'var(--success)',
  warning: 'var(--warning)',
  negative: 'var(--destructive)',
  accent: 'var(--chart-3)',
}

/** A stage's time as its station reads it; none for a stage the record holds no time for. */
export function stageTimeText(stage: ReplayStage | undefined): string | null {
  if (!stage) return null
  if (stage.state === 'skipped') return 'skipped'
  if (stage.state === 'hidden') return 'hidden'
  if (stage.state === 'unrecorded') return 'not recorded'
  if (stage.ms === undefined) return null
  const text = stage.ms > 0 && stage.ms < 1 ? `${stage.ms.toFixed(2)}ms` : formatLatency(stage.ms)
  if (stage.clock === 'end_to_end') return `${text} end to end`
  if (stage.clock === 'first_byte') return `${text} to first byte`
  if (stage.clock === 'receiving') return `${text} receiving`
  return text
}

// ---------------------------------------------------------------- station satellites

/** A dot on a station's rim for each thing the stage did: a question answered or timed out, an attempt served or failed. */
export interface SatelliteDot {
  color: string
  label: string
}

const SATELLITE_COLOR = {
  answered: 'var(--success)',
  timeout: 'var(--warning)',
  failed: 'var(--destructive)',
  skipped: 'var(--border-strong)',
}

export function satellitesOf(stage: ReplayStage | undefined): SatelliteDot[] {
  if (!stage || stage.state !== 'ran') return []
  if (stage.id === 'signals') {
    const detail = (stage as ReplayStage<'signals'>).detail
    return [
      ...detail.questions.map((question) => ({
        color: SATELLITE_COLOR[question.state],
        label: `${question.rule}: ${question.top ? question.top.key : question.state}`,
      })),
      ...detail.keywords.map((keyword) => ({ color: 'var(--chart-1)', label: keyword })),
    ].slice(0, 9)
  }
  if (stage.id === 'upstream') {
    return (stage as ReplayStage<'upstream'>).detail.attempts.map((attempt) => ({
      color: attempt.status > 0 && attempt.status < 400 ? 'var(--success)' : 'var(--destructive)',
      label: `${attempt.model}: ${attempt.status || 'no reply'}`,
    }))
  }
  return []
}

// ---------------------------------------------------------------- pipeline layout

export const STATION_RADIUS = 21
export const LINE_Y = 32
export const LABEL_TOP = 66
export const LABEL_HEIGHT = 70
const ROW_HEIGHT = LABEL_TOP + LABEL_HEIGHT + 22
const PAD_X = 24
const MIN_SLOT = 116

export type Point = readonly [number, number]

export interface PipelineLayout {
  width: number
  height: number
  slot: number
  stations: Point[]
  /** The packet's way into each stage, then out of the last: polylines from center to center. */
  edges: Point[][]
}

/** Stations on one line, or on two rows that turn at the right edge when the card is narrow. */
export function pipelineLayout(width: number): PipelineLayout {
  const single = (width - 2 * PAD_X) / STAGE_IDS.length >= MIN_SLOT
  const perRow = single ? STAGE_IDS.length : STAGE_IDS.length / 2
  const slot = (width - 2 * PAD_X) / perRow
  const stations: Point[] = STAGE_IDS.map((_, index) => {
    if (single || index < perRow) return [PAD_X + slot * (index + 0.5), LINE_Y] as const
    const column = STAGE_IDS.length - 1 - index
    return [PAD_X + slot * (column + 0.5), LINE_Y + ROW_HEIGHT] as const
  })
  const edges: Point[][] = stations.map((point, index) => {
    if (index === 0) return [[0, LINE_Y], point]
    const from = stations[index - 1]
    if (from[1] === point[1]) return [from, point]
    const turn = width - 8
    return [from, [turn, from[1]], [turn, point[1]], point]
  })
  const last = stations[stations.length - 1]
  edges.push([last, [single ? width : 0, last[1]]])
  return { width, height: (single ? 1 : 2) * ROW_HEIGHT - 12, slot, stations, edges }
}

function lengthOf(points: Point[]): number {
  let total = 0
  for (let index = 1; index < points.length; index += 1) {
    total += Math.hypot(
      points[index][0] - points[index - 1][0],
      points[index][1] - points[index - 1][1],
    )
  }
  return total
}

/** The point `fraction` of the way along a polyline. */
export function pointAlong(points: Point[], fraction: number): Point {
  const total = lengthOf(points)
  let left = Math.max(0, Math.min(1, fraction)) * total
  for (let index = 1; index < points.length; index += 1) {
    const [x0, y0] = points[index - 1]
    const [x1, y1] = points[index]
    const piece = Math.hypot(x1 - x0, y1 - y0)
    if (left <= piece || index === points.length - 1) {
      const t = piece > 0 ? left / piece : 1
      return [x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]
    }
    left -= piece
  }
  return points[points.length - 1]
}

// ---------------------------------------------------------------- session strip

/** The most requests the strip draws at once; a longer session shows the window around the one playing. */
export const STRIP_WINDOW = 240
const MAX_LANES = 4

const PALETTE = [
  'var(--chart-1)',
  'var(--chart-3)',
  'var(--chart-4)',
  'var(--chart-7)',
  'var(--chart-6)',
  'var(--chart-5)',
  'var(--chart-2)',
]

/** A colour per model, in the order the session first used each. */
export function modelPalette(requests: ReplayRequest[]): Map<string, string> {
  const colors = new Map<string, string>()
  for (const request of requests) {
    const model = request.call.model
    if (model && !colors.has(model)) colors.set(model, PALETTE[colors.size % PALETTE.length])
  }
  return colors
}

/** The strip's lanes: the main agent, then each subagent by first call, the rest sharing the last lane. */
export function stripLanes(requests: ReplayRequest[]): {
  labels: string[]
  laneOf: Map<string, number>
} {
  const order: string[] = []
  for (const request of requests) {
    const agent = request.call.agent || 'main'
    if (!order.includes(agent)) order.push(agent)
  }
  order.sort((left, right) => (left === 'main' ? -1 : right === 'main' ? 1 : 0))
  const laneOf = new Map<string, number>()
  const labels: string[] = []
  order.forEach((agent, index) => {
    laneOf.set(agent, Math.min(index, MAX_LANES - 1))
    if (index < MAX_LANES - 1 || order.length === MAX_LANES) {
      labels.push(agent === 'main' ? 'Main agent' : agent.replace(/^subagent/, 'Subagent'))
    } else if (index === MAX_LANES - 1) {
      labels.push(`${order.length - MAX_LANES + 1} more agents`)
    }
  })
  return { labels, laneOf }
}

export interface SegmentMark {
  /** The task segment the routing memory put the request in: its instruction's, for a tool turn or side call. */
  segment?: number
  /** How an instruction met its segment. */
  move?: 'opened' | 'continued' | 'returned'
}

const SEGMENT_PALETTE = [
  'var(--chart-2)',
  'var(--chart-4)',
  'var(--chart-5)',
  'var(--chart-7)',
  'var(--chart-6)',
  'var(--chart-3)',
]

export function segmentColor(segment: number): string {
  return SEGMENT_PALETTE[(Math.max(1, segment) - 1) % SEGMENT_PALETTE.length]
}

/**
 * The routing memory's task segments along the session: each instruction's
 * from its record's session policy trace, and each tool turn or side call its
 * agent's last instruction's (a subagent keeps a memory of its own). A request
 * whose record has not loaded has none yet.
 */
export function segmentTrack(
  requests: ReplayRequest[],
  records: ReadonlyMap<string, { session_policy?: { utility?: { segment?: number } } }>,
): SegmentMark[] {
  const seen = new Map<string, Set<number>>()
  const current = new Map<string, number>()
  return requests.map((request) => {
    const agent = request.call.agent || 'main'
    const record = records.get(request.recordId)
    const segment = record?.session_policy?.utility?.segment
    if (segment !== undefined) {
      const known = seen.get(agent) ?? new Set<number>()
      const move =
        segment === current.get(agent) ? 'continued' : known.has(segment) ? 'returned' : 'opened'
      seen.set(agent, known.add(segment))
      current.set(agent, segment)
      return { segment, move }
    }
    return record && request.kind !== 'instruction' && current.has(agent)
      ? { segment: current.get(agent) }
      : {}
  })
}

/** The first request the strip draws, so the one playing stays in its window. */
export function stripWindowStart(current: number, total: number): number {
  if (total <= STRIP_WINDOW) return 0
  return Math.min(Math.max(0, current - STRIP_WINDOW / 2), total - STRIP_WINDOW)
}
