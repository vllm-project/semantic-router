import { memo, useId, type ReactNode } from 'react'
import type { LucideIcon } from 'lucide-react'
import {
  BookMarked,
  BrainCircuit,
  CircleDollarSign,
  Clock,
  Flame,
  ListOrdered,
  Shuffle,
} from 'lucide-react'

import { Card, CopyButton, IconTile, cn, type Tone } from '../ui'
import type { SessionView } from './routingMemoryTypes'
import { deltaLabel, formatPercent, formatTokens, formatUsd, runsOf } from './routingMemoryLayout'
import { harnessName } from '../components/marks/brandMarks'
import { HarnessMark, LiveDot, ModelLabel } from '../components/marks/BrandMarks.tsx'
import { MotionNumber } from '../components/marks/MotionNumber'

export function KpiCard({
  icon,
  tone,
  label,
  value,
  format,
  hint,
  series,
  className,
  children,
}: {
  icon: LucideIcon
  tone: Tone
  label: string
  value: number
  format: (value: number) => string
  hint?: ReactNode
  /** The per-turn series under the card: what it plots, and the drawing. */
  series?: { label: string; chart: ReactNode }
  className?: string
  children?: ReactNode
}) {
  return (
    <Card className={cn('gap-0 overflow-hidden py-0 transition-shadow hover:shadow-md', className)}>
      <div className="flex flex-col gap-2.5 px-4 pb-3 pt-4">
        <span className="flex items-center gap-2 text-[13px] font-medium text-muted-foreground">
          <IconTile icon={icon} tone={tone} size="xs" />
          {label}
        </span>
        <MotionNumber
          value={value}
          format={format}
          className="text-[26px] font-semibold leading-none tracking-[-0.03em] text-foreground"
        />
        {hint ? <div className="text-xs leading-5 text-muted-foreground">{hint}</div> : null}
        {children}
      </div>
      {series ? (
        <div className="mt-auto">
          <div className="px-4 pb-0.5 text-[10px] font-medium uppercase tracking-[0.08em] text-subtle-foreground">
            {series.label}
          </div>
          {series.chart}
        </div>
      ) : null}
    </Card>
  )
}

/**
 * A per-turn series on a fixed scale, so its swings read true: 0–1 for a
 * probability, zero to the series' largest value for a count or a cost.
 */
function Spark({ data, color, max }: { data: number[]; color: string; max: number }) {
  const id = useId().replace(/[^a-zA-Z0-9]/g, '')
  const width = 120
  const height = 38
  const scale = max > 0 ? max : 1
  const points = data.map(
    (value, index) =>
      [
        (index / Math.max(1, data.length - 1)) * width,
        height - 2 - (Math.max(0, value) / scale) * (height - 5),
      ] as const,
  )
  const line = points
    .map(([x, y], index) => `${index === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`)
    .join(' ')
  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      className="block w-full"
      style={{ height }}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={`spark-${id}`} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity={0.24} />
          <stop offset="100%" stopColor={color} stopOpacity={0} />
        </linearGradient>
      </defs>
      <path d={`${line} L${width},${height} L0,${height} Z`} fill={`url(#spark-${id})`} />
      <path
        d={line}
        fill="none"
        stroke={color}
        strokeWidth={1.6}
        strokeLinejoin="round"
        strokeLinecap="round"
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  )
}

function CostBars({ view }: { view: SessionView }) {
  const { cost_usd: cost } = view.summary
  const rows = [
    { label: 'Actual', value: cost.actual, color: '#0072B2' },
    { label: 'Always keep', value: cost.always_keep, color: '#999999' },
    { label: 'Always best', value: cost.always_best, color: '#E69F00' },
  ]
  const max = Math.max(...rows.map((row) => row.value), 1e-9)
  return (
    <div className="flex flex-col gap-1.5">
      {rows.map((row) => (
        <div
          key={row.label}
          className="grid grid-cols-[5.5rem_1fr_4.5rem] items-center gap-2 text-xs"
        >
          <span className="text-muted-foreground">{row.label}</span>
          <span className="h-1.5 overflow-hidden rounded-full bg-muted" aria-hidden="true">
            <span
              className="block h-full origin-left rounded-full transition-transform duration-700 ease-out"
              style={{ transform: `scaleX(${row.value / max})`, background: row.color }}
            />
          </span>
          <span className="text-right font-mono tabular-nums text-foreground">
            {formatUsd(row.value)}
          </span>
        </div>
      ))}
    </div>
  )
}

function ModelStrip({
  view,
  modelColors,
}: {
  view: SessionView
  modelColors: Map<string, string>
}) {
  const { turns } = view
  const runs = runsOf(turns, (turn) => turn.step.model)
  return (
    <svg
      viewBox={`0 0 ${turns.length} 10`}
      preserveAspectRatio="none"
      className="block h-[38px] w-full"
      aria-hidden="true"
    >
      {runs.map((run) => (
        <rect
          key={run.first}
          x={run.first}
          y={2}
          width={run.last - run.first + 1}
          height={8}
          fill={modelColors.get(turns[run.first].step.model) ?? 'var(--muted)'}
        />
      ))}
    </svg>
  )
}

/** The session at a glance, each figure from its summary with the per-turn series behind it. */
export const SessionKpis = memo(function SessionKpis({
  view,
  modelColors,
}: {
  view: SessionView
  modelColors: Map<string, string>
}) {
  const { summary, turns } = view
  const recorded =
    summary.recorded_turns ?? turns.filter((turn) => turn.source !== 'unrecorded').length
  const answered = Math.max(recorded - summary.fallbacks, 0)
  const unavailable =
    summary.unavailable_fallbacks ??
    turns.filter((turn) => turn.fallback_cause === 'unavailable').length
  const delta = deltaLabel(summary.cost_usd.actual, summary.cost_usd.always_best)
  const maxRequests = Math.max(...turns.map((turn) => turn.requests), 0)
  const maxCost = Math.max(...turns.map((turn) => turn.cost.total), 0)
  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-5">
      <KpiCard
        icon={ListOrdered}
        tone="violet"
        label="Turns"
        value={summary.turns}
        format={(v) => Math.round(v).toLocaleString()}
        hint={`${summary.requests.toLocaleString()} requests · ${summary.segments} ${summary.segments === 1 ? 'segment' : 'segments'}`}
        series={{
          label: `Requests per turn · 0–${maxRequests}`,
          chart: (
            <Spark
              data={turns.map((turn) => turn.requests)}
              color="var(--chart-3)"
              max={maxRequests}
            />
          ),
        }}
      />
      <KpiCard
        icon={CircleDollarSign}
        tone="blue"
        label="Cost against counterfactuals"
        value={summary.cost_usd.actual}
        format={formatUsd}
        hint={
          <span
            className={cn(
              delta.tone === 'better' && 'text-success-foreground',
              delta.tone === 'worse' && 'text-warning-foreground',
            )}
          >
            {delta.text} against always best
          </span>
        }
        series={{
          label: `Cost per turn · 0–${formatUsd(maxCost)}`,
          chart: (
            <Spark
              data={turns.map((turn) => turn.cost.total)}
              color="var(--chart-1)"
              max={maxCost}
            />
          ),
        }}
      >
        <CostBars view={view} />
      </KpiCard>
      <KpiCard
        icon={Flame}
        tone="orange"
        label="Cache savings"
        value={summary.cache.savings_usd}
        format={formatUsd}
        hint={`${formatTokens(summary.cache.read_tokens)} read · ${formatTokens(summary.cache.write_tokens)} written`}
        series={{
          label: 'P(warm) per turn · 0–1',
          chart: (
            <Spark
              data={turns.map((turn) => turn.cache.p_warm_at_turn)}
              color="var(--chart-7)"
              max={1}
            />
          ),
        }}
      />
      <KpiCard
        icon={Shuffle}
        tone="gold"
        label="Switches"
        value={summary.switches}
        format={(v) => Math.round(v).toLocaleString()}
        hint={`${summary.escalations} escalations · ${summary.flaps} flaps`}
        series={{
          label: 'Model per turn',
          chart: <ModelStrip view={view} modelColors={modelColors} />,
        }}
      />
      <KpiCard
        icon={BrainCircuit}
        tone="teal"
        label="Decision-model answers"
        value={recorded ? answered / recorded : 0}
        format={(v) => (recorded ? formatPercent(v, 0) : '—')}
        hint={
          recorded
            ? `${answered} of ${recorded} recorded · ${summary.fallbacks} fallback${summary.fallbacks === 1 ? '' : 's'}${unavailable ? ` (${unavailable} call failed)` : ''}`
            : 'The session policy recorded no turn'
        }
        series={{
          label: 'Answer confidence per turn · 0–1',
          chart: (
            <Spark data={turns.map((turn) => turn.confidence)} color="var(--chart-4)" max={1} />
          ),
        }}
      />
    </div>
  )
})

function SessionTimes({ first, last }: { first: string; last: string }) {
  const from = new Date(first)
  const to = new Date(last)
  const sameDay = from.toDateString() === to.toDateString()
  return (
    <span className="inline-flex items-center gap-1">
      <Clock aria-hidden="true" className="size-3.5" />
      {from.toLocaleString()} → {sameDay ? to.toLocaleTimeString() : to.toLocaleString()}
    </span>
  )
}

/** Whose session it is: the harness, the session ref, its recipe, its window and the models it used. */
export const SessionHero = memo(function SessionHero({
  view,
  modelColors,
}: {
  view: SessionView
  modelColors: Map<string, string>
}) {
  const { summary } = view
  const models = [...new Set(view.turns.map((turn) => turn.step.model))]
  return (
    <section
      aria-label="Session"
      className="relative overflow-hidden rounded-xl border border-border bg-card shadow-xs"
    >
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(60%_120%_at_0%_0%,var(--glow-brand),transparent_60%)]"
      />
      <div className="relative flex flex-wrap items-center gap-4 px-5 py-4">
        <span className="grid size-12 shrink-0 place-items-center rounded-2xl border border-border bg-surface shadow-sm">
          <HarnessMark harness={summary.harness} size={28} label={harnessName(summary.harness)} />
        </span>
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <h2 className="text-[17px] font-semibold tracking-[-0.01em] text-foreground">
              {harnessName(summary.harness)} session
            </h2>
            <span className="inline-flex items-center gap-1.5 text-[13px] text-foreground/85">
              <LiveDot live={summary.live} />
              {summary.live ? 'Memory held now' : 'Memory expired; turns from Replay'}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
            <span className="inline-flex items-center gap-0.5 font-mono text-foreground/85">
              {summary.session_ref}
              <CopyButton
                value={summary.session_ref}
                label="Copy the session ref"
                className="size-6"
              />
            </span>
            <span className="inline-flex items-center gap-1">
              <BookMarked aria-hidden="true" className="size-3.5" />
              {summary.recipe}
            </span>
            <SessionTimes first={summary.first_at} last={summary.last_at} />
          </div>
        </div>
        <ul aria-label="Models in this session" className="flex flex-wrap items-center gap-1.5">
          {models.map((model) => (
            <li
              key={model}
              className="inline-flex items-center gap-1.5 rounded-full border border-border bg-surface px-2 py-1 text-xs text-foreground shadow-xs"
            >
              <span
                aria-hidden="true"
                className="size-2 rounded-full"
                style={{ background: modelColors.get(model) ?? 'var(--muted)' }}
              />
              <ModelLabel model={model} size={13} />
            </li>
          ))}
        </ul>
      </div>
    </section>
  )
})
