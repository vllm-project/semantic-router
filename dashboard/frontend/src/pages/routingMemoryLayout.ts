// Pure layout and formatting for the routing-memory page: palettes, turn
// positions with idle gaps, scales, the Sankey and the segment graph.
import type {
  FleetView,
  ModelStep,
  Probabilities,
  SessionSummary,
  SessionView,
  Transition,
  TurnTrace,
  UtilityTerms,
} from './routingMemoryTypes'

/**
 * Okabe–Ito, a palette that stays distinct under the common colour-vision
 * deficiencies. Yellow is last: too light for thin lines on a light surface.
 */
export const PALETTE = [
  '#0072B2',
  '#E69F00',
  '#009E73',
  '#D55E00',
  '#56B4E9',
  '#CC79A7',
  '#999999',
  '#F0E442',
] as const

/** Paul Tol's "muted" scheme for models: colour-blind safe and apart from the action colours. */
export const MODEL_PALETTE = [
  '#332288',
  '#44AA99',
  '#882255',
  '#999933',
  '#88CCEE',
  '#CC6677',
  '#117733',
  '#AA4499',
  '#DDCC77',
] as const

/** Paul Tol's "light" scheme for the task-segment bands, drawn behind everything else. */
export const SEGMENT_PALETTE = [
  '#77AADD',
  '#EE8866',
  '#44BB99',
  '#EEDD88',
  '#FFAABB',
  '#99DDFF',
  '#BBCC33',
  '#AAAA00',
  '#DDDDDD',
] as const

export const ACTION_COLORS: Record<string, string> = {
  keep: '#0072B2',
  effort_up: '#E69F00',
  model_up: '#D55E00',
  next_model: '#CC79A7',
  down: '#009E73',
  fresh: '#56B4E9',
  return: '#999999',
}

export const ACTION_LABELS: Record<string, string> = {
  keep: 'Keep',
  effort_up: 'Raise effort',
  model_up: 'Switch up',
  next_model: 'Next model',
  down: 'De-escalate',
  fresh: 'Fresh',
  return: 'Return',
}

export const COST_PARTS = [
  { key: 'uncached', label: 'Uncached input', color: '#0072B2' },
  { key: 'cache_read', label: 'Cache read', color: '#56B4E9' },
  { key: 'cache_write', label: 'Cache write', color: '#E69F00' },
  { key: 'output', label: 'Output', color: '#CC79A7' },
] as const

export const FEEDBACK_COLORS = {
  'negative-explicit': '#D55E00',
  'negative-implicit': '#E69F00',
  neutral: '#999999',
  positive: '#009E73',
} as const

export const actionColor = (action: string) => ACTION_COLORS[action] ?? PALETTE[6]
export const actionLabel = (action: string) => ACTION_LABELS[action] ?? action.replace(/_/g, ' ')

export function categoryColors(
  keys: string[],
  palette: readonly string[] = PALETTE,
): Map<string, string> {
  const out = new Map<string, string>()
  keys.forEach((key, index) => out.set(key, palette[index % palette.length]))
  return out
}

export const stepKey = (step: ModelStep) => `${step.model}|${step.effort ?? ''}`
export const stepLabel = (step: ModelStep) =>
  step.effort ? `${step.model} · ${step.effort}` : step.model

const EFFORT_LEVELS: Record<string, number> = {
  none: 0,
  minimal: 0,
  low: 1,
  medium: 2,
  high: 3,
  xhigh: 4,
  max: 4,
}
export const effortLevel = (effort: string | null | undefined) =>
  effort ? (EFFORT_LEVELS[effort] ?? 2) : 0

export function topAnswer(probabilities: Probabilities): [string, number] {
  let best: [string, number] = ['', 0]
  for (const [key, value] of Object.entries(probabilities)) if (value > best[1]) best = [key, value]
  return best
}

export const negativeMass = (feedback: Probabilities) =>
  Object.entries(feedback).reduce(
    (sum, [key, value]) => (key.startsWith('negative') ? sum + value : sum),
    0,
  )

/** Extra horizontal space for an idle gap, in turn widths: none under a minute, at most 2.5. */
export function gapUnits(gapSeconds: number): number {
  if (gapSeconds <= 60) return 0
  return Math.min(2.5, 0.4 + 0.5 * Math.log2(gapSeconds / 60))
}

export interface TurnSlot {
  index: number
  /** Centre of the turn, in turn widths from the left edge. */
  center: number
  /** Width of the idle gap drawn before it, in turn widths. */
  gapBefore: number
  /** The gap outlived the held model's cache TTL. */
  idlePastTtl: boolean
}

export function turnSlots(turns: TurnTrace[]): { slots: TurnSlot[]; span: number } {
  let cursor = 0
  const slots = turns.map((turn, index) => {
    const gap = index === 0 ? 0 : gapUnits(turn.gap_s)
    cursor += gap
    const slot = {
      index,
      center: cursor + 0.5,
      gapBefore: gap,
      idlePastTtl: index > 0 && turn.gap_s >= (turns[index - 1].cache.ttl_s || 300),
    }
    cursor += 1
    return slot
  })
  return { slots, span: Math.max(cursor, 1) }
}

/** A window of turns, [start, end) by index. */
export interface TurnWindow {
  start: number
  end: number
}

/** Above this many turns the timeline draws a window of them and a mini-map of all. */
export const WINDOW_TURNS = 48
export const MIN_WINDOW_TURNS = 12

/** `span` turns, kept inside the session and as close to `start` as that allows. */
export function clampWindow(start: number, span: number, count: number): TurnWindow {
  const size = Math.max(Math.min(span, count), Math.min(MIN_WINDOW_TURNS, count))
  const from = Math.max(0, Math.min(Math.round(start), count - size))
  return { start: from, end: from + size }
}

/** The window a session opens on: all of it when short, else the turns up to the selected one. */
export function initialWindow(count: number, selected: number | null): TurnWindow {
  if (count <= WINDOW_TURNS) return { start: 0, end: count }
  const at = selected ?? count - 1
  return clampWindow(at - WINDOW_TURNS + 8, WINDOW_TURNS, count)
}

/** The window moved the least that shows `index`. */
export function windowShowing(window: TurnWindow, index: number, count: number): TurnWindow {
  if (index >= window.start && index < window.end) return window
  const span = window.end - window.start
  return index < window.start
    ? clampWindow(index - 2, span, count)
    : clampWindow(index - span + 3, span, count)
}

export interface Run {
  /** Indexes into the turns drawn, inclusive. */
  first: number
  last: number
}

/** Consecutive turns that share `keyOf`. */
export function runsOf<T>(items: T[], keyOf: (item: T) => string | number): Run[] {
  const runs: Run[] = []
  items.forEach((item, index) => {
    const current = runs[runs.length - 1]
    if (current && keyOf(items[current.last]) === keyOf(item)) current.last = index
    else runs.push({ first: index, last: index })
  })
  return runs
}

/** The index of the turn whose slot holds x, by bisection over the sorted centres. */
export function nearestIndex(centres: number[], x: number): number {
  let lo = 0
  let hi = centres.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (x > (centres[mid] + centres[mid + 1]) / 2) lo = mid + 1
    else hi = mid
  }
  return lo
}

/** The warm probability at `seconds` since the last write, linear between the curve's points. */
export function interpolateCurve(curve: [number, number][], seconds: number): number {
  if (curve.length === 0) return 0
  if (seconds <= curve[0][0]) return curve[0][1]
  for (let index = 1; index < curve.length; index += 1) {
    const [x1, y1] = curve[index]
    const [x0, y0] = curve[index - 1]
    if (seconds <= x1) {
      if (x1 === x0) return y1
      return y0 + ((y1 - y0) * (seconds - x0)) / (x1 - x0)
    }
  }
  return curve[curve.length - 1][1]
}

export function linear(domain: [number, number], range: [number, number]) {
  const [d0, d1] = domain
  const [r0, r1] = range
  const span = d1 - d0 || 1
  return (value: number) => r0 + ((value - d0) / span) * (r1 - r0)
}

/** Round tick values covering [min, max]. */
export function niceTicks(min: number, max: number, count = 4): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return []
  if (max === min) return [min]
  const raw = (max - min) / count
  const magnitude = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((m) => m >= raw) ?? raw
  const ticks: number[] = []
  for (let value = Math.ceil(min / step) * step; value <= max + step * 1e-9; value += step) {
    ticks.push(Number(value.toFixed(10)))
  }
  return ticks
}

export function formatUsd(value: number): string {
  const abs = Math.abs(value)
  const sign = value < 0 ? '−' : ''
  if (abs === 0) return '$0'
  if (abs < 0.01) return `${sign}$${abs.toFixed(4)}`
  if (abs < 10) return `${sign}$${abs.toFixed(3)}`
  return `${sign}$${abs.toFixed(2)}`
}

export function formatTokens(value: number): string {
  if (value >= 1e6) return `${(value / 1e6).toFixed(2)}M`
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)}K`
  return String(Math.round(value))
}

export function formatDuration(seconds: number): string {
  if (seconds < 90) return `${Math.round(seconds)} s`
  if (seconds < 5400) return `${Math.round(seconds / 60)} min`
  return `${(seconds / 3600).toFixed(1)} h`
}

export const formatPercent = (value: number, digits = 0) => `${(value * 100).toFixed(digits)}%`

export interface WaterfallStep {
  key: keyof Omit<UtilityTerms, 'u'>
  label: string
  value: number
  start: number
  end: number
}

const WATERFALL_TERMS: { key: keyof Omit<UtilityTerms, 'u'>; label: string; sign: 1 | -1 }[] = [
  { key: 'quality', label: 'Quality gain', sign: 1 },
  { key: 'tokens', label: 'Token cost', sign: -1 },
  { key: 'cache', label: 'Cache value lost', sign: -1 },
  { key: 'latency', label: 'Latency', sign: -1 },
  { key: 'friction', label: 'Switch friction', sign: -1 },
  { key: 'hysteresis', label: 'Hysteresis', sign: -1 },
]

/** The utility of an action as a waterfall: quality first, then each cost, ending at u. */
export function utilityWaterfall(terms: UtilityTerms): WaterfallStep[] {
  let running = 0
  return WATERFALL_TERMS.map(({ key, label, sign }) => {
    const value = sign * terms[key]
    const step = { key, label, value, start: running, end: running + value }
    running += value
    return step
  })
}

/**
 * The waterfall's value axis. Quality is usually an order of magnitude above
 * the cost terms, so when every running total sits well above zero the axis
 * starts just below them and the bars that would reach zero are drawn broken.
 */
export function waterfallDomain(steps: WaterfallStep[], u: number, runnerUp?: number) {
  const values = [
    u,
    ...steps.map((step) => step.end),
    ...(runnerUp === undefined ? [] : [runnerUp]),
  ]
  const lo = Math.min(...values)
  const hi = Math.max(...values)
  const pad = Math.max((hi - lo) * 0.18, 0.005)
  const floor = lo - pad
  if (floor <= 0 || lo < (hi - lo) * 1.5)
    return { floor: Math.min(0, floor), ceil: hi + pad, broken: false }
  return { floor, ceil: hi + pad, broken: true }
}

export function rankedActions(turn: TurnTrace): [string, UtilityTerms][] {
  return Object.entries(turn.utilities).sort((a, b) => b[1].u - a[1].u)
}

export interface SankeyNode {
  key: string
  step: ModelStep
  side: 'from' | 'to'
  value: number
  y: number
  height: number
}

export interface SankeyLink {
  from: SankeyNode
  to: SankeyNode
  count: number
  /** Top of the band at each end. */
  y0: number
  y1: number
  width: number
}

export function sankeyLayout(transitions: Transition[], height: number, gap = 10) {
  const total = transitions.reduce((sum, link) => sum + link.count, 0) || 1
  const build = (side: 'from' | 'to') => {
    const values = new Map<string, { step: ModelStep; value: number }>()
    for (const link of transitions) {
      const step = link[side]
      const entry = values.get(stepKey(step)) ?? { step, value: 0 }
      entry.value += link.count
      values.set(stepKey(step), entry)
    }
    const entries = [...values.entries()].sort((a, b) => b[1].value - a[1].value)
    const usable = Math.max(height - gap * Math.max(entries.length - 1, 0), 1)
    let y = 0
    return entries.map(([key, { step, value }]) => {
      const node: SankeyNode = { key, step, side, value, y, height: (value / total) * usable }
      y += node.height + gap
      return node
    })
  }
  const left = build('from')
  const right = build('to')
  const scale = (left[0]?.height ?? 0) / (left[0]?.value || 1)
  const leftOffset = new Map(left.map((node) => [node.key, node.y]))
  const rightOffset = new Map(right.map((node) => [node.key, node.y]))
  const links: SankeyLink[] = [...transitions]
    .sort((a, b) => b.count - a.count)
    .map((link) => {
      const from = left.find((node) => node.key === stepKey(link.from)) as SankeyNode
      const to = right.find((node) => node.key === stepKey(link.to)) as SankeyNode
      const width = link.count * scale
      const y0 = leftOffset.get(from.key) ?? 0
      const y1 = rightOffset.get(to.key) ?? 0
      leftOffset.set(from.key, y0 + width)
      rightOffset.set(to.key, y1 + width)
      return { from, to, count: link.count, y0, y1, width }
    })
  return { left, right, links }
}

export interface SegmentEdge {
  from: number
  to: number
  count: number
  /** The move back was a return to an earlier segment. */
  returns: boolean
}

/** Moves between segments in turn order, counted; a move answered "returns" is a return. */
export function segmentEdges(turns: TurnTrace[]): SegmentEdge[] {
  const edges = new Map<string, SegmentEdge>()
  for (let index = 1; index < turns.length; index += 1) {
    const from = turns[index - 1].segment_id
    const to = turns[index].segment_id
    if (from === to) continue
    const returns = topAnswer(turns[index].continuity)[0].startsWith('returns')
    const id = `${from}>${to}`
    const edge = edges.get(id) ?? { from, to, count: 0, returns }
    edge.count += 1
    edge.returns = edge.returns || returns
    edges.set(id, edge)
  }
  return [...edges.values()]
}

/** The step that served most of a segment's turns. */
export function dominantStep(turns: TurnTrace[], segmentId: number): ModelStep | null {
  const counts = new Map<string, { step: ModelStep; n: number }>()
  for (const turn of turns) {
    if (turn.segment_id !== segmentId) continue
    const entry = counts.get(stepKey(turn.step)) ?? { step: turn.step, n: 0 }
    entry.n += 1
    counts.set(stepKey(turn.step), entry)
  }
  let best: { step: ModelStep; n: number } | null = null
  for (const entry of counts.values()) if (!best || entry.n > best.n) best = entry
  return best?.step ?? null
}

/** The turn a session opens on: its last decision that was not a plain keep, else its last turn. */
export function initialTurn(view: SessionView): number {
  for (let index = view.turns.length - 1; index >= 0; index -= 1) {
    const chosen = view.turns[index].chosen
    if (chosen && chosen !== 'keep') return index
  }
  return Math.max(view.turns.length - 1, 0)
}

export function modelColorsOf(view: SessionView): Map<string, string> {
  const models: string[] = []
  const add = (model: string) => {
    if (!models.includes(model)) models.push(model)
  }
  view.turns.forEach((turn) => add(turn.step.model))
  view.transitions.forEach((link) => {
    add(link.from.model)
    add(link.to.model)
  })
  return categoryColors(models, MODEL_PALETTE)
}

/** A fleet group's name; requests without a harness or recipe come back as an empty one. */
export function groupLabel(group: string): string {
  return group || 'none'
}

/** The actual cost against the best counterfactual, signed, and plain 0% when they are the same. */
export function deltaLabel(
  actual: number,
  best: number,
): { text: string; tone: 'better' | 'worse' | 'same' } {
  const delta = best ? actual / best - 1 : 0
  if (Math.abs(delta) < 0.005) return { text: '0%', tone: 'same' }
  return delta < 0
    ? { text: `−${formatPercent(-delta)}`, tone: 'better' }
    : { text: `+${formatPercent(delta)}`, tone: 'worse' }
}

/**
 * The harnesses to filter by: the one chosen, the fleet's harness groups for the whole window, and those on
 * the sessions loaded; a client without a harness can't be filtered for, so it is left out.
 */
export function harnessOptions(
  chosen: string,
  fleet: Pick<FleetView, 'switching'> | null | undefined,
  sessions: Pick<SessionSummary, 'harness'>[],
): string[] {
  return [
    ...new Set(
      [
        chosen,
        ...(fleet?.switching ?? []).map((row) => row.group),
        ...sessions.map((s) => s.harness),
      ].filter(Boolean),
    ),
  ]
}
