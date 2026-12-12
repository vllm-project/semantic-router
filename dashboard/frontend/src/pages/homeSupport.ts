import { ListTree, Lock, ServerOff, type LucideIcon } from 'lucide-react'

import type { Tone } from '../ui'
import { isInsightsNoCurrency } from '../utils/insightsCost'
import { describeUnpricedReason } from './insightsCostAccounting'
import type { InsightsUnavailableReason } from './insightsPageApi'
import type {
  InsightsAggregateCurrencySummary,
  InsightsAggregateResponse,
  InsightsRecord,
  InsightsTrafficBucket,
  InsightsTrafficSeries,
} from './insightsPageTypes'
import type { RunSummary } from './insightsRunTypes'

export type HomeRange = '1h' | '24h' | '7d'

export const HOME_RANGES: { value: HomeRange; label: string }[] = [
  { value: '1h', label: '1h' },
  { value: '24h', label: '24h' },
  { value: '7d', label: '7d' },
]

export const HOME_RANGE_LABEL: Record<HomeRange, string> = {
  '1h': 'last hour',
  '24h': 'last 24 hours',
  '7d': 'last 7 days',
}

const MINUTE_MS = 60_000
const HOUR_MS = 60 * MINUTE_MS
const DAY_MS = 24 * HOUR_MS

const RANGE_MS: Record<HomeRange, number> = { '1h': HOUR_MS, '24h': DAY_MS, '7d': 7 * DAY_MS }

// 5-minute, 1-hour and 6-hour buckets.
const BUCKETS: Record<HomeRange, number> = { '1h': 12, '24h': 24, '7d': 28 }

/** The interval the replay aggregate splits each range into, as its `interval` takes it. */
export const TRAFFIC_INTERVAL: Record<HomeRange, string> = { '1h': '5m', '24h': '1h', '7d': '6h' }

/** Why Home has no traffic to show, by the reason the replay API gave. */
export const TRAFFIC_UNAVAILABLE: Record<
  InsightsUnavailableReason,
  { title: string; description: string; tone: Tone; icon: LucideIcon }
> = {
  replay_off: {
    title: 'Traffic metrics need Router Replay',
    description:
      'Turn on the router_replay plugin for a recipe, then send a request through the gateway.',
    tone: 'blue',
    icon: ListTree,
  },
  router_unreachable: {
    title: 'Traffic is unavailable while the router is unreachable',
    description: 'Requests, latency and spend appear here once the router API answers again.',
    tone: 'slate',
    icon: ServerOff,
  },
  forbidden: {
    title: 'Your role cannot read Router Replay',
    description: 'Traffic metrics need the replay.read permission. Ask an admin for access.',
    tone: 'slate',
    icon: Lock,
  },
}

export function readHomeRange(value: string | null): HomeRange {
  return value === '1h' || value === '7d' ? value : '24h'
}

export function percentile(values: readonly number[], p: number): number | undefined {
  if (values.length === 0) return undefined
  const sorted = [...values].sort((left, right) => left - right)
  const rank = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1))
  return sorted[rank]
}

const durationOf = (record: InsightsRecord) =>
  record.lifecycle_state !== 'in_progress' &&
  typeof record.duration_ms === 'number' &&
  record.duration_ms >= 0
    ? record.duration_ms
    : undefined

export interface LatencyStats {
  p50?: number
  p95?: number
  /** How many records the percentiles read. */
  sampled: number
}

export function latencyStats(records: readonly InsightsRecord[]): LatencyStats {
  const durations = records.map(durationOf).filter((value): value is number => value !== undefined)
  return {
    p50: percentile(durations, 50),
    p95: percentile(durations, 95),
    sampled: durations.length,
  }
}

export interface TrafficPoint {
  /** The start of the interval, in ms since the epoch. */
  start: number
  requests: number
  cached: number
  failed: number
  p50?: number
  p95?: number
  /** Spend in the lead currency. */
  cost: number
  /** What the interval would have cost without routing, when any request was compared. */
  baseline?: number
}

export interface TrafficView {
  points: TrafficPoint[]
  intervalMs: number
  /** The points cover the whole range; otherwise only the newest records of it. */
  coversRange: boolean
  /** The records the points read, when they come from the newest records rather than the aggregate. */
  sampled?: number
  currency?: string
  /** Latency percentiles over everything the points read. */
  latency: { p50?: number; p95?: number }
  hasBaseline: boolean
}

const isFailed = (state: InsightsRecord['lifecycle_state']) =>
  state === 'failed' || state === 'aborted'

const leadCost = (bucket: InsightsTrafficBucket, currency?: string) =>
  currency ? bucket.cost.find((group) => group.currency === currency) : bucket.cost[0]

// The aggregate's since is to the minute, so its series can end in a sliver of
// the current minute; it folds into the full interval before it, which keeps
// the latency of the busier one.
function foldTail(buckets: InsightsTrafficBucket[], count: number): InsightsTrafficBucket[] {
  if (buckets.length <= count) return buckets
  const tail = buckets.slice(count - 1)
  const busiest = tail.reduce((best, bucket) => (bucket.requests > best.requests ? bucket : best))
  const costs = new Map<string, InsightsAggregateCurrencySummary>()
  for (const group of tail.flatMap((bucket) => bucket.cost)) {
    const total = costs.get(group.currency)
    costs.set(
      group.currency,
      total
        ? {
            ...total,
            total_saved: total.total_saved + group.total_saved,
            baseline_spend: total.baseline_spend + group.baseline_spend,
            actual_spend: total.actual_spend + group.actual_spend,
            total_spend: (total.total_spend ?? 0) + (group.total_spend ?? 0),
            cost_record_count: total.cost_record_count + group.cost_record_count,
          }
        : { ...group },
    )
  }
  return [
    ...buckets.slice(0, count - 1),
    {
      start: tail[0].start,
      requests: tail.reduce((sum, bucket) => sum + bucket.requests, 0),
      cached: tail.reduce((sum, bucket) => sum + bucket.cached, 0),
      failed: tail.reduce((sum, bucket) => sum + bucket.failed, 0),
      latency_p50_ms: busiest.latency_p50_ms,
      latency_p95_ms: busiest.latency_p95_ms,
      cost: [...costs.values()],
    },
  ]
}

/** The range's traffic from the aggregate's series, in the lead currency of its spend. */
export function trafficFromSeries(
  series: InsightsTrafficSeries,
  range: HomeRange,
  currency?: string,
): TrafficView {
  const buckets = foldTail(series.buckets, BUCKETS[range])
  const lead = currency ?? buckets.flatMap((bucket) => bucket.cost)[0]?.currency
  let hasBaseline = false
  const points = buckets.map((bucket): TrafficPoint => {
    const cost = leadCost(bucket, lead)
    const spend = cost?.total_spend ?? cost?.actual_spend ?? 0
    const compared = Boolean(cost && cost.cost_record_count > 0)
    if (compared) hasBaseline = true
    return {
      start: Date.parse(bucket.start),
      requests: bucket.requests,
      cached: bucket.cached,
      failed: bucket.failed,
      p50: bucket.latency_p50_ms,
      p95: bucket.latency_p95_ms,
      cost: spend,
      // Without routing, each compared request costs its baseline instead,
      // which is the spend plus the net saving.
      baseline: spend + (compared && cost ? cost.total_saved : 0),
    }
  })
  return {
    points,
    intervalMs: series.interval_seconds * 1000,
    coversRange: true,
    currency: lead,
    latency: { p50: series.latency_p50_ms, p95: series.latency_p95_ms },
    hasBaseline,
  }
}

/**
 * The traffic of the newest records, for a router whose aggregate has no
 * series: the whole range when they hold every record of it, else the span
 * from the oldest of them to now. Cost counts only the records priced in
 * the Spend figure's currency.
 */
export function trafficFromWindow(
  records: readonly InsightsRecord[],
  range: HomeRange,
  windowTotal: number,
  now = Date.now(),
  currency?: string,
): TrafficView {
  const times = records.map((record) => Date.parse(record.timestamp)).filter(Number.isFinite)
  const coversRange = windowTotal <= records.length || times.length === 0
  const count = BUCKETS[range]
  const start = coversRange ? now - RANGE_MS[range] : Math.min(...times)
  const width = Math.max(1, (now - start) / count)
  const points: TrafficPoint[] = Array.from({ length: count }, (_, index) => ({
    start: start + index * width,
    requests: 0,
    cached: 0,
    failed: 0,
    cost: 0,
    baseline: 0,
  }))
  const durations: number[][] = Array.from({ length: count }, () => [])
  let hasBaseline = false
  for (const record of records) {
    const time = Date.parse(record.timestamp)
    if (!Number.isFinite(time) || time < start || time > now) continue
    const index = Math.min(count - 1, Math.floor((time - start) / width))
    const point = points[index]
    point.requests += 1
    if (record.from_cache) point.cached += 1
    if (isFailed(record.lifecycle_state)) point.failed += 1
    const sameCurrency = Boolean(record.currency) && record.currency === currency
    const spend = sameCurrency && typeof record.actual_cost === 'number' ? record.actual_cost : 0
    const compared = sameCurrency && typeof record.baseline_cost === 'number'
    if (compared) hasBaseline = true
    point.cost += spend
    point.baseline = (point.baseline ?? 0) + (compared ? (record.baseline_cost ?? 0) : spend)
    const duration = durationOf(record)
    if (duration !== undefined) durations[index].push(duration)
  }
  durations.forEach((values, index) => {
    points[index].p50 = percentile(values, 50)
    points[index].p95 = percentile(values, 95)
  })
  const stats = latencyStats(records)
  return {
    points,
    intervalMs: width,
    coversRange,
    sampled: records.length,
    currency,
    latency: { p50: stats.p50, p95: stats.p95 },
    hasBaseline,
  }
}

/** The range's traffic: the aggregate's series when the router returns one, else the newest records'. */
export function homeTrafficView(
  aggregate: HomeAggregate | null,
  window: TrafficView | null,
  range: HomeRange,
): TrafficView | null {
  if (aggregate?.traffic && hasTrafficSeries(aggregate)) {
    return trafficFromSeries(aggregate.traffic, range, spendSummary(aggregate).currency)
  }
  return window
}

/** The p95 of each interval for a sparkline, carrying the last one through intervals without any. */
export function carriedP95(points: readonly TrafficPoint[]): number[] {
  let previous = 0
  return points.map((point) => {
    previous = point.p95 ?? previous
    return previous
  })
}

const TICK_STEPS = [5, 10, 15, 30, 60, 120, 180, 240, 360, 720, 1440].map(
  (minutes) => minutes * MINUTE_MS,
)

/**
 * Round local times that label a time axis from start to end with at most
 * about `target` ticks, such as every 4 hours on the hour for a day, and the
 * step between them.
 */
export function timeTicks(
  start: number,
  end: number,
  target = 6,
): { ticks: number[]; stepMs: number } {
  const span = Math.max(0, end - start)
  const stepMs = TICK_STEPS.find((step) => span / step <= target) ?? DAY_MS
  const unit = stepMs >= DAY_MS ? 'day' : stepMs >= HOUR_MS ? 'hour' : 'minute'
  const cursor = new Date(start)
  if (unit === 'day') cursor.setHours(0, 0, 0, 0)
  else if (unit === 'hour') cursor.setMinutes(0, 0, 0)
  else cursor.setSeconds(0, 0)
  const ticks: number[] = []
  while (cursor.getTime() <= end) {
    const round =
      unit === 'day' ||
      (unit === 'hour'
        ? cursor.getHours() % (stepMs / HOUR_MS) === 0
        : cursor.getMinutes() % (stepMs / MINUTE_MS) === 0)
    if (round && cursor.getTime() >= start) ticks.push(cursor.getTime())
    if (unit === 'day') cursor.setDate(cursor.getDate() + 1)
    else if (unit === 'hour') cursor.setHours(cursor.getHours() + 1)
    else cursor.setMinutes(cursor.getMinutes() + 1)
  }
  return { ticks, stepMs }
}

/** How long ago a refresh was, for the range control's tooltip. */
export function formatUpdatedAgo(at: number, now: number): string {
  const seconds = Math.max(0, Math.round((now - at) / 1000))
  if (seconds < 5) return 'Updated just now'
  if (seconds < 60) return `Updated ${seconds} s ago`
  const minutes = Math.floor(seconds / 60)
  return minutes < 60
    ? `Updated ${minutes} min ago`
    : `Updated at ${new Date(at).toLocaleTimeString()}`
}

export interface SpendSummary {
  currency?: string
  spend: number
  /**
   * The compared requests' reference cost less their model cost, before the
   * Router's own calls; undefined when no request was compared.
   */
  saved?: number
  /** The compared requests' model cost and reference cost. */
  actual?: number
  baseline?: number
  /** What the Router's own calls cost (decision model and similar), apart from the models'. */
  routerCalls: number
  /** The priced calls the total leaves out because another currency or plain units price them. */
  otherCurrencies: { currency: string; calls: number }[]
  /** Calls with no price at all. */
  noPrice: number
  /** Why calls go unpriced, by reason, as the aggregate counts them. */
  noPriceReasons?: Record<string, number>
}

type SpendGroup = Pick<
  InsightsAggregateCurrencySummary,
  | 'total_saved'
  | 'gross_saved'
  | 'baseline_spend'
  | 'actual_spend'
  | 'router_call_spend'
  | 'total_spend'
  | 'cost_record_count'
> & { currency?: string }

const groupSpend = (group: SpendGroup) => Math.abs(group.total_spend ?? group.actual_spend ?? 0)
// A router without gross_saved reports the same difference as its two spends.
const grossSaved = (group: SpendGroup) =>
  group.gross_saved ?? group.baseline_spend - group.actual_spend
const isCurrency = (currency?: string) =>
  Boolean(currency?.trim()) && !isInsightsNoCurrency(currency)

/**
 * The totals in one currency: the real currency that carries the most spend,
 * else the plain price units when nothing else is priced. Calls priced in
 * anything else are counted, never added.
 */
export function spendSummary(aggregate: Pick<InsightsAggregateResponse, 'summary'>): SpendSummary {
  const summary = aggregate.summary
  const groups: SpendGroup[] = summary.by_currency?.length ? summary.by_currency : [summary]
  const priced = (group: SpendGroup) => groupSpend(group) > 0 || group.cost_record_count > 0
  const real = groups.filter((group) => isCurrency(group.currency) && priced(group))
  const pool = real.length ? real : groups
  const lead = pool.reduce((best, group) => (groupSpend(group) > groupSpend(best) ? group : best))
  const compared = lead.cost_record_count > 0
  return {
    currency: lead.currency,
    spend: lead.total_spend ?? lead.actual_spend,
    saved: compared ? grossSaved(lead) : undefined,
    actual: compared ? lead.actual_spend : undefined,
    baseline: compared ? lead.baseline_spend : undefined,
    routerCalls: lead.router_call_spend ?? 0,
    otherCurrencies: groups
      .filter((group) => group !== lead && groupSpend(group) > 0)
      .map((group) => ({ currency: group.currency ?? '', calls: group.cost_record_count })),
    noPrice: summary.coverage?.unpriced_records ?? 0,
    noPriceReasons: summary.coverage?.unpriced_reasons,
  }
}

/** The calls a spend total leaves out, as a short hint; none when it leaves out nothing. */
export function unpricedHint(money: Pick<SpendSummary, 'otherCurrencies' | 'noPrice'>) {
  const calls = money.otherCurrencies.reduce((sum, group) => sum + group.calls, 0) + money.noPrice
  if (calls > 0) return `${calls.toLocaleString('en-US')} call${calls === 1 ? '' : 's'} unpriced`
  return money.otherCurrencies.length ? 'Some calls unpriced' : undefined
}

/** Why the total leaves those calls out, in words. */
export function unpricedNote(
  money: Pick<SpendSummary, 'currency' | 'otherCurrencies' | 'noPrice' | 'noPriceReasons'>,
): string {
  const lead = isCurrency(money.currency) ? money.currency : 'plain price units'
  const parts = money.otherCurrencies.map(({ currency, calls }) => {
    const count = calls > 0 ? `${calls.toLocaleString('en-US')} calls` : 'Calls'
    return isCurrency(currency)
      ? `${count} priced in ${currency.trim().toUpperCase()}`
      : `${count} priced in plain units, by rates set without a currency`
  })
  const reasons = Object.entries(money.noPriceReasons ?? {})
    .sort(([, left], [, right]) => right - left)
    .map(([reason]) => describeUnpricedReason(reason))
  if (money.noPrice > 0)
    parts.push(
      `${money.noPrice.toLocaleString('en-US')} without a price` +
        (reasons.length ? ` (${reasons.join(', ')})` : ''),
    )
  return `The total is in ${lead} only. Not added: ${parts.join('; ')}.`
}

export function greeting(hour: number): string {
  if (hour < 5) return 'Good evening'
  if (hour < 12) return 'Good morning'
  if (hour < 18) return 'Good afternoon'
  return 'Good evening'
}

/** The largest values of a distribution, with their share of the whole. */
export function topShares(
  values: readonly { name: string; value: number }[] | undefined,
  limit = 6,
): { name: string; value: number; share: number }[] {
  const entries = (values ?? []).filter((entry) => entry.name && entry.value > 0)
  const total = entries.reduce((sum, entry) => sum + entry.value, 0)
  return [...entries]
    .sort((left, right) => right.value - left.value)
    .slice(0, limit)
    .map((entry) => ({ ...entry, share: total > 0 ? (entry.value / total) * 100 : 0 }))
}

// ---------------------------------------------------------------- replay reads

/** The newest records Home lists. */
export const HOME_RECENT_LIMIT = 7
/** The newest records Home charts when the router's aggregate has no traffic series. */
export const HOME_WINDOW_LIMIT = 100
/** The newest agent runs Home reads session titles from. */
export const HOME_RUN_LIMIT = 20

/** The parts of the replay aggregate Home shows. */
export type HomeAggregate = Pick<
  InsightsAggregateResponse,
  'record_count' | 'lifecycle' | 'summary' | 'model_selection' | 'decision_distribution' | 'traffic'
>

export function homeAggregate(aggregate: InsightsAggregateResponse): HomeAggregate {
  const { record_count, lifecycle, summary, model_selection, decision_distribution, traffic } =
    aggregate
  return {
    record_count,
    lifecycle,
    summary,
    model_selection: model_selection ?? [],
    decision_distribution: decision_distribution ?? [],
    ...(traffic ? { traffic } : {}),
  }
}

/** Whether the aggregate carries the range's traffic in intervals. */
export function hasTrafficSeries(aggregate: HomeAggregate | null): boolean {
  return Boolean(aggregate?.traffic?.buckets?.length)
}

/** Whether the range's traffic has to be drawn from its newest records instead. */
export function needsTrafficWindow(aggregate: HomeAggregate | null): boolean {
  return Boolean(aggregate && aggregate.record_count > 0 && !hasTrafficSeries(aggregate))
}

/** The start of a range, to the minute, so the reads of one minute share one query. */
export function homeSince(range: HomeRange, now: number): string {
  return new Date(Math.floor(now / MINUTE_MS) * MINUTE_MS - RANGE_MS[range]).toISOString()
}

export function homeQuery(params: Record<string, string | number>): string {
  return `?${new URLSearchParams(
    Object.entries(params).map(([key, value]) => [key, String(value)]),
  ).toString()}`
}

/**
 * Where run titles are read from: a day back, or the oldest listed record when
 * it is older, so the scan holds the sessions of every listed record.
 */
export function runTitlesSince(rows: readonly InsightsRecord[], now: number): string {
  const oldest = Math.min(
    now - DAY_MS,
    ...rows.map((record) => Date.parse(record.timestamp)).filter(Number.isFinite),
  )
  return new Date(Math.floor(oldest / MINUTE_MS) * MINUTE_MS).toISOString()
}

/** The sessions of the listed records that neither the record nor a read title names. */
export function untitledSessions(
  rows: readonly InsightsRecord[],
  titles: Readonly<Record<string, string>>,
): string[] {
  const sessions = rows.flatMap((record) =>
    record.session_id && !record.session_name && !titles[record.session_id]
      ? [record.session_id]
      : [],
  )
  return [...new Set(sessions)]
}

/** The names the runs give their sessions. */
export function runTitles(runs: readonly RunSummary[]): Record<string, string> {
  return Object.fromEntries(
    runs.flatMap((run) =>
      run.session_id && run.session_name?.trim() ? [[run.session_id, run.session_name]] : [],
    ),
  )
}

/** What Home last showed for a range, kept for the tab's session. */
export interface HomeSnapshot {
  savedAt: number
  aggregate: HomeAggregate | null
  rows: InsightsRecord[]
  /** The newest records' traffic, for a router whose aggregate has no series. */
  window: TrafficView | null
  titles: Record<string, string>
  /** The range's requests by agent harness, when the router counted them. */
  harnessCounts?: Record<string, number>
}

const SNAPSHOT_VERSION = 1

export function homeSnapshotKey(scope: string, range: HomeRange): string {
  return `vsr.home.v${SNAPSHOT_VERSION}:${scope}:${range}`
}

export function serializeHomeSnapshot(snapshot: HomeSnapshot): string {
  return JSON.stringify({ v: SNAPSHOT_VERSION, ...snapshot })
}

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

/** A stored snapshot, when this version wrote it within the last day. */
export function parseHomeSnapshot(text: string | null, now: number): HomeSnapshot | null {
  if (!text) return null
  let value: unknown
  try {
    value = JSON.parse(text)
  } catch {
    return null
  }
  if (
    !isObject(value) ||
    value.v !== SNAPSHOT_VERSION ||
    typeof value.savedAt !== 'number' ||
    now - value.savedAt > DAY_MS ||
    !Array.isArray(value.rows) ||
    (value.aggregate !== null && !isObject(value.aggregate)) ||
    (value.window !== null && !(isObject(value.window) && Array.isArray(value.window.points))) ||
    !isObject(value.titles)
  ) {
    return null
  }
  return {
    savedAt: value.savedAt,
    aggregate: value.aggregate as HomeAggregate | null,
    rows: value.rows as InsightsRecord[],
    window: value.window as TrafficView | null,
    titles: value.titles as Record<string, string>,
    ...(isObject(value.harnessCounts)
      ? { harnessCounts: value.harnessCounts as Record<string, number> }
      : {}),
  }
}
