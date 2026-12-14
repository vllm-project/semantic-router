import { useRef, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { motion, useReducedMotion } from 'framer-motion'
import type { LucideIcon } from 'lucide-react'
import {
  Database,
  ExternalLink,
  FlaskConical,
  Gauge,
  Microscope,
  RotateCcw,
  Scale,
  Tags,
  Timer,
  Wrench,
} from 'lucide-react'

import { Card, CardContent, CardHeader, CardTitle, Segmented, cn } from '../ui'
import type { Probabilities, TurnTrace } from './routingMemoryTypes'
import {
  FEEDBACK_COLORS,
  actionColor,
  actionLabel,
  formatDuration,
  formatPercent,
  formatTokens,
  formatUsd,
  linear,
  niceTicks,
  rankedActions,
  utilityWaterfall,
  waterfallDomain,
} from './routingMemoryLayout'
import { FEEDBACK_ICONS, actionIcon, ruleInfo, sourceInfo, warmth } from './routingMemoryIcons'
import { HarnessLabel, ModelLabel } from '../components/marks/BrandMarks'
import { ChartFrame, HoverTip, TipRow } from './RoutingMemoryChart'
import { EASE_OUT } from '../components/marks/MotionNumber'
import { useElementWidth } from './useElementWidth'

function ProbabilityBars({
  title,
  values,
  colors,
  icons,
  empty,
}: {
  title: string
  values: Probabilities
  colors?: Record<string, string>
  icons?: Record<string, LucideIcon>
  empty: string
}) {
  const entries = Object.entries(values).sort((a, b) => b[1] - a[1])
  return (
    <div className="flex flex-col gap-1.5">
      <div className="text-[11px] font-semibold uppercase tracking-[0.08em] text-subtle-foreground">
        {title}
      </div>
      {entries.length === 0 ? <div className="text-xs text-subtle-foreground">{empty}</div> : null}
      {entries.map(([key, value], index) => {
        const Icon = icons?.[key]
        return (
          <div key={key} className="grid grid-cols-[8rem_1fr_3rem] items-center gap-2 text-xs">
            <span className="flex min-w-0 items-center gap-1.5 text-foreground">
              {Icon ? (
                <Icon
                  aria-hidden="true"
                  className="size-3 shrink-0"
                  strokeWidth={2.2}
                  style={{ color: colors?.[key] }}
                />
              ) : null}
              <span className={cn('truncate', index === 0 && 'font-medium')}>{key}</span>
            </span>
            <span className="h-1.5 overflow-hidden rounded-full bg-muted" aria-hidden="true">
              <span
                className="block h-full origin-left rounded-full transition-transform duration-500 ease-out"
                style={{
                  transform: `scaleX(${Math.max(0, Math.min(1, value))})`,
                  background: colors?.[key] ?? 'var(--primary)',
                }}
              />
            </span>
            <span className="text-right font-mono tabular-nums">{formatPercent(value)}</span>
          </div>
        )
      })}
    </div>
  )
}

function Fact({
  label,
  icon: Icon,
  value,
}: {
  label: string
  icon?: LucideIcon
  value: ReactNode
}) {
  return (
    <div className="flex items-center justify-between gap-3 border-b border-border/60 py-1.5 text-xs last:border-0">
      <span className="flex items-center gap-1.5 text-muted-foreground">
        {Icon ? <Icon aria-hidden="true" className="size-3.5" strokeWidth={2} /> : null}
        {label}
      </span>
      <span className="text-right font-mono tabular-nums text-foreground">{value}</span>
    </div>
  )
}

function Pill({
  icon: Icon,
  children,
  color,
  title,
}: {
  icon: LucideIcon
  children: ReactNode
  color?: string
  title?: string
}) {
  return (
    <span
      title={title}
      className={cn(
        'inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium leading-4',
        color
          ? 'text-white shadow-xs'
          : 'border border-border-strong bg-surface-subtle text-foreground/85',
      )}
      style={color ? { background: color } : undefined}
    >
      <Icon aria-hidden="true" className="size-3" strokeWidth={2.4} />
      {children}
    </span>
  )
}

function UtilityWaterfall({ turn, scope }: { turn: TurnTrace; scope: string }) {
  const reduced = useReducedMotion() ?? false
  const ranked = rankedActions(turn)
  const [pick, setPick] = useState<{ turn: number; action: string } | null>(null)
  const action = pick?.turn === turn.turn ? pick.action : turn.chosen
  const shown = turn.utilities[action]
    ? action
    : turn.utilities[turn.chosen]
      ? turn.chosen
      : ranked[0][0]
  const terms = turn.utilities[shown]
  const runnerUp = ranked.find(([name]) => name !== shown)
  const steps = utilityWaterfall(terms)
  const [wrapRef, width] = useElementWidth<HTMLDivElement>(520)
  const svgRef = useRef<SVGSVGElement>(null)
  const [hover, setHover] = useState<{ index: number; x: number; y: number } | null>(null)

  const height = 260
  const left = 52
  const bottom = 46
  const { floor, ceil, broken } = waterfallDomain(steps, terms.u, runnerUp?.[1].u)
  const y = linear([floor, ceil], [height - bottom, 14])
  const columns = steps.length + 1
  const slot = (width - left - 12) / columns
  const barWidth = Math.min(slot * 0.62, 56)
  const xOf = (index: number) => left + slot * index + slot / 2
  const ticks = niceTicks(floor, ceil, 4)
  const clip = (value: number) => Math.max(value, floor)
  const base = y(clip(0))
  const breakMark = (index: number) => {
    const x0 = xOf(index) - barWidth / 2
    const yb = height - bottom - 7
    const q = barWidth / 4
    return `M${x0},${yb}l${q},-4l${q},4l${q},-4l${q},4`
  }
  const grow = (top: number, size: number, order: number) =>
    reduced
      ? {
          initial: false as const,
          animate: { attrY: top, height: size },
          transition: { duration: 0 },
        }
      : {
          initial: { attrY: base, height: 0 },
          animate: { attrY: top, height: size },
          transition: { duration: 0.4, ease: EASE_OUT, delay: order * 0.03 },
        }
  const valueLabel = (index: number, value: number, top: number, bottomY: number) => (
    <text
      x={xOf(index)}
      y={value >= 0 ? top - 4 : bottomY + 11}
      textAnchor="middle"
      fontSize={10}
      fill="var(--foreground)"
    >
      {value >= 0 ? '+' : '−'}
      {Math.abs(value).toFixed(3)}
    </text>
  )
  const point = (event: React.MouseEvent<SVGElement>, index: number) => {
    const box = (event.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect()
    setHover({ index, x: event.clientX - box.left, y: event.clientY - box.top })
  }

  return (
    <ChartFrame
      title="Decision anatomy"
      icon={Microscope}
      tone="violet"
      description="The action's utility built up term by term; the dashed line is the runner-up, and a zigzag marks an axis that does not start at zero."
      scope={`${scope}-turn-${turn.turn}`}
      svgRef={svgRef}
    >
      <Segmented
        aria-label="Action"
        value={shown}
        onValueChange={(value) => setPick({ turn: turn.turn, action: value })}
        options={ranked.map(([name]) => {
          const Icon = actionIcon(name)
          return {
            value: name,
            label: actionLabel(name),
            icon: (
              <Icon aria-hidden="true" className="size-3.5" style={{ color: actionColor(name) }} />
            ),
          }
        })}
      />
      <div ref={wrapRef} className="relative">
        <svg
          ref={svgRef}
          onMouseLeave={() => setHover(null)}
          width={width}
          height={height}
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`Utility of ${actionLabel(shown)} at turn ${turn.turn}: ${terms.u.toFixed(3)}`}
        >
          {ticks.map((tick) => (
            <g key={tick}>
              <line
                x1={left}
                x2={width - 8}
                y1={y(tick)}
                y2={y(tick)}
                stroke="var(--border)"
                strokeDasharray="3 4"
              />
              <text
                x={left - 8}
                y={y(tick) + 3}
                textAnchor="end"
                fontSize={10}
                fill="var(--subtle-foreground)"
              >
                {tick.toFixed(2)}
              </text>
            </g>
          ))}
          {broken ? null : (
            <line x1={left} x2={width - 8} y1={y(0)} y2={y(0)} stroke="var(--border-strong)" />
          )}
          {steps.map((step, index) => {
            const top = y(Math.max(step.start, step.end))
            const bottomY = y(clip(Math.min(step.start, step.end)))
            return (
              <g key={step.key}>
                <motion.rect
                  x={xOf(index) - barWidth / 2}
                  width={barWidth}
                  rx={2}
                  fill={step.value >= 0 ? '#009E73' : '#D55E00'}
                  fillOpacity={0.9}
                  onMouseMove={(event) => point(event, index)}
                  {...grow(top, Math.max(bottomY - top, 1), index)}
                />
                {valueLabel(index, step.value, top, bottomY)}
                {broken && Math.min(step.start, step.end) < floor ? (
                  <path d={breakMark(index)} fill="none" stroke="var(--card)" strokeWidth={2.5} />
                ) : null}
                {index < steps.length - 1 ? (
                  <line
                    x1={xOf(index) + barWidth / 2}
                    x2={xOf(index + 1) - barWidth / 2}
                    y1={y(step.end)}
                    y2={y(step.end)}
                    stroke="var(--muted-foreground)"
                    strokeDasharray="2 2"
                  />
                ) : null}
                <text
                  x={xOf(index)}
                  y={height - bottom + 14}
                  textAnchor="middle"
                  fontSize={10}
                  fill="var(--muted-foreground)"
                >
                  {step.label.split(' ')[0]}
                </text>
                <text
                  x={xOf(index)}
                  y={height - bottom + 26}
                  textAnchor="middle"
                  fontSize={10}
                  fill="var(--subtle-foreground)"
                >
                  {step.label.split(' ').slice(1).join(' ')}
                </text>
              </g>
            )
          })}
          <motion.rect
            x={xOf(steps.length) - barWidth / 2}
            width={barWidth}
            rx={2}
            fill={actionColor(shown)}
            onMouseMove={(event) => point(event, steps.length)}
            {...grow(
              y(Math.max(terms.u, clip(0))),
              Math.max(Math.abs(y(clip(0)) - y(terms.u)), 1),
              steps.length,
            )}
          />
          <text
            x={xOf(steps.length)}
            y={height - bottom + 14}
            textAnchor="middle"
            fontSize={10}
            fontWeight={600}
            fill="var(--foreground)"
          >
            u
          </text>
          {broken ? (
            <path d={breakMark(steps.length)} fill="none" stroke="var(--card)" strokeWidth={2.5} />
          ) : null}
          <text
            x={xOf(steps.length)}
            y={y(terms.u) - 4}
            textAnchor="middle"
            fontSize={10}
            fontWeight={600}
            fill="var(--foreground)"
          >
            {terms.u.toFixed(3)}
          </text>
          {runnerUp ? (
            <g>
              <line
                x1={left}
                x2={width - 8}
                y1={y(runnerUp[1].u)}
                y2={y(runnerUp[1].u)}
                stroke={actionColor(runnerUp[0])}
                strokeDasharray="6 4"
                strokeWidth={1.5}
              />
              <text
                x={left + 4}
                y={y(runnerUp[1].u) - 4}
                textAnchor="start"
                fontSize={10}
                fill="var(--muted-foreground)"
              >
                {actionLabel(runnerUp[0])} {runnerUp[1].u.toFixed(3)}
              </text>
            </g>
          ) : null}
        </svg>
        {hover ? (
          <HoverTip x={hover.x} y={hover.y} width={width}>
            {hover.index < steps.length ? (
              <>
                <TipRow
                  label={steps[hover.index].label}
                  value={steps[hover.index].value.toFixed(4)}
                />
                <TipRow label="Running total" value={steps[hover.index].end.toFixed(4)} />
              </>
            ) : (
              <>
                <TipRow
                  label={`u · ${actionLabel(shown)}`}
                  icon={actionIcon(shown)}
                  iconColor={actionColor(shown)}
                  value={terms.u.toFixed(4)}
                />
                {runnerUp ? (
                  <TipRow
                    label={`Lead over ${actionLabel(runnerUp[0])}`}
                    value={(terms.u - runnerUp[1].u).toFixed(4)}
                  />
                ) : null}
              </>
            )}
          </HoverTip>
        ) : null}
      </div>
    </ChartFrame>
  )
}

function CounterfactualBars({ turn }: { turn: TurnTrace }) {
  const rows = [
    { label: 'Actual', value: turn.cost.total, color: '#0072B2' },
    { label: 'Always keep', value: turn.counterfactual.always_keep.cost, color: '#999999' },
    { label: 'Always best', value: turn.counterfactual.always_best.cost, color: '#E69F00' },
  ]
  const max = Math.max(...rows.map((row) => row.value), 1e-9)
  return (
    <div className="flex flex-col gap-1" aria-hidden="true">
      {rows.map((row) => (
        <div key={row.label} className="grid grid-cols-[5.5rem_1fr] items-center gap-2">
          <span className="text-[11px] text-muted-foreground">{row.label}</span>
          <span className="h-2 overflow-hidden rounded-full bg-muted">
            <span
              className="block h-full origin-left rounded-full transition-transform duration-500 ease-out"
              style={{ transform: `scaleX(${row.value / max})`, background: row.color }}
            />
          </span>
        </div>
      ))}
    </div>
  )
}

function outcomeText(outcome: TurnTrace['outcome']): string {
  if (!outcome) return 'pending'
  if (outcome.session_end) return 'session ended'
  return `${outcome.feedback ?? '—'}${outcome.tool_failures ? `, ${outcome.tool_failures} tool failures` : ''}${outcome.test ? `, test ${outcome.test}` : ''}`
}

export default function RoutingMemoryAnatomy({
  turn,
  scope,
  harness,
}: {
  turn: TurnTrace
  scope: string
  /** The session's harness, which sent every turn of it. */
  harness?: string
}) {
  const cf = turn.counterfactual
  const source = sourceInfo(turn)
  const rule = turn.rule_fired ? ruleInfo(turn.rule_fired) : null
  const warm = warmth(turn.cache.p_warm_at_turn)
  const ActionIcon = actionIcon(turn.chosen)
  const empty =
    turn.source === 'unrecorded'
      ? 'Not recorded: the session policy recorded nothing for this turn.'
      : 'No answer: the deterministic fallback decided.'
  const outcomeIcon = turn.outcome?.feedback ? FEEDBACK_ICONS[turn.outcome.feedback] : undefined
  return (
    <section
      aria-label={`Decision at turn ${turn.turn}`}
      className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)_minmax(0,1fr)]"
    >
      <Card className="gap-3">
        <CardHeader>
          <CardTitle className="flex flex-wrap items-center gap-2">
            <span className="text-[15px]">Turn {turn.turn}</span>
            {turn.chosen ? (
              <Pill icon={ActionIcon} color={actionColor(turn.chosen)}>
                {actionLabel(turn.chosen)}
              </Pill>
            ) : (
              <Pill icon={ActionIcon}>not scored</Pill>
            )}
            {rule ? (
              <Pill icon={rule.icon} title={rule.detail}>
                rule: {turn.rule_fired}
              </Pill>
            ) : null}
            <Pill icon={source.icon} title={source.detail}>
              {source.label}
            </Pill>
          </CardTitle>
          <div className="mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
            {harness !== undefined ? <HarnessLabel harness={harness} size={14} /> : null}
            <ModelLabel
              model={turn.step.model}
              effort={turn.step.effort}
              size={14}
              className="text-foreground"
            />
          </div>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          {rule ? (
            <p className="flex items-start gap-2 rounded-lg bg-surface-subtle px-2.5 py-2 text-xs text-muted-foreground">
              <rule.icon
                aria-hidden="true"
                className="mt-0.5 size-3.5 shrink-0 text-foreground/70"
              />
              {rule.detail}
            </p>
          ) : null}
          <ProbabilityBars title="Continuity" values={turn.continuity} empty={empty} />
          <ProbabilityBars
            title="Feedback"
            values={turn.feedback}
            colors={FEEDBACK_COLORS}
            icons={FEEDBACK_ICONS}
            empty={empty}
          />
          <div>
            <Fact label="Role · type" icon={Tags} value={`${turn.role} · ${turn.type}`} />
            <Fact
              label="Complexity · pace"
              icon={Gauge}
              value={`${turn.complexity} · ${turn.pace}`}
            />
            <Fact
              label="Tool results (failed)"
              icon={Wrench}
              value={`${turn.deterministic.tool_results} (${turn.deterministic.tool_failures})`}
            />
            <Fact
              label="Test"
              icon={FlaskConical}
              value={
                turn.deterministic.test && turn.deterministic.test !== 'none'
                  ? turn.deterministic.test
                  : '—'
              }
            />
            <Fact
              label="Retry · interrupt"
              icon={RotateCcw}
              value={`${turn.deterministic.retry ? 'yes' : 'no'} · ${turn.deterministic.interrupt ? 'yes' : 'no'}`}
            />
            <Fact
              label="Cache prefix"
              icon={Database}
              value={`${formatTokens(turn.cache.prefix_tokens)} tokens`}
            />
            <Fact
              label="Idle before · TTL"
              icon={Timer}
              value={`${formatDuration(turn.gap_s)} · ${formatDuration(turn.cache.ttl_s)}`}
            />
            <Fact
              label="Warm at turn"
              icon={warm.icon}
              value={
                <span className="inline-flex items-center gap-1.5">
                  <span className="font-sans text-muted-foreground">{warm.label}</span>
                  {formatPercent(turn.cache.p_warm_at_turn)}
                </span>
              }
            />
          </div>
        </CardContent>
      </Card>
      {Object.keys(turn.utilities).length > 0 ? (
        <UtilityWaterfall turn={turn} scope={scope} />
      ) : (
        <Card className="gap-3">
          <CardHeader>
            <CardTitle>Decision anatomy</CardTitle>
          </CardHeader>
          <CardContent className="text-sm text-muted-foreground">
            The session policy has not scored this turn, so there are no utilities to break down.
            Its inputs and costs are still recorded.
          </CardContent>
        </Card>
      )}
      <Card className="gap-3">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Scale aria-hidden="true" className="size-4 text-muted-foreground" />
            Counterfactual
          </CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          <table className="w-full table-fixed text-xs">
            <caption className="sr-only">
              This turn's cost against the counterfactual policies
            </caption>
            <thead>
              <tr className="text-muted-foreground">
                <th scope="col" className="w-[28%] py-1 text-left font-medium">
                  Policy
                </th>
                <th scope="col" className="py-1 text-left font-medium">
                  Step
                </th>
                <th scope="col" className="w-[22%] py-1 text-right font-medium">
                  Cost
                </th>
              </tr>
            </thead>
            <tbody className="tabular-nums">
              {[
                { label: 'Actual', step: turn.step, cost: turn.cost.total, strong: true },
                { label: 'Always keep', step: cf.always_keep.step, cost: cf.always_keep.cost },
                { label: 'Always best', step: cf.always_best.step, cost: cf.always_best.cost },
              ].map((row) => (
                <tr key={row.label} className="border-t border-border/60">
                  <th
                    scope="row"
                    className={cn(
                      'py-1.5 pr-2 text-left font-sans',
                      row.strong ? 'font-medium' : 'font-normal text-muted-foreground',
                    )}
                  >
                    {row.label}
                  </th>
                  <td className="py-1.5 pr-2">
                    <ModelLabel
                      model={row.step.model}
                      effort={row.step.effort}
                      size={13}
                      compact
                      className="max-w-full"
                    />
                  </td>
                  <td className="py-1.5 text-right font-mono">{formatUsd(row.cost)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <CounterfactualBars turn={turn} />
          <div>
            <Fact
              label="Margin over keep"
              value={`${turn.margin >= 0 ? '+' : '−'}${Math.abs(turn.margin).toFixed(4)}`}
            />
            <Fact label="Requests" value={turn.requests} />
            <Fact
              label="Uncached · read"
              value={`${formatUsd(turn.cost.uncached)} · ${formatUsd(turn.cost.cache_read)}`}
            />
            <Fact
              label="Write · output"
              value={`${formatUsd(turn.cost.cache_write)} · ${formatUsd(turn.cost.output)}`}
            />
            <Fact label="Outcome" icon={outcomeIcon} value={outcomeText(turn.outcome)} />
          </div>
          {turn.replay_ids.length ? (
            <div className="flex flex-col gap-1 text-xs">
              <span className="text-muted-foreground">Replay records</span>
              <div className="flex flex-wrap gap-x-3 gap-y-1">
                {turn.replay_ids.map((id) => (
                  <Link
                    key={id}
                    to={`/observe/requests/${encodeURIComponent(id)}`}
                    className="inline-flex items-center gap-1 font-mono text-primary underline-offset-4 hover:underline"
                  >
                    {id}
                    <ExternalLink aria-hidden="true" className="size-3" />
                  </Link>
                ))}
              </div>
            </div>
          ) : null}
        </CardContent>
      </Card>
    </section>
  )
}
