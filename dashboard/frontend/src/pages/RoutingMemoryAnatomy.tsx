import { useRef, useState, type ReactNode } from 'react'
import { motion, useReducedMotion } from 'framer-motion'
import type { LucideIcon } from 'lucide-react'
import {
  CircleDot,
  Database,
  FlaskConical,
  Gauge,
  Microscope,
  Milestone,
  RotateCcw,
  Tags,
  Timer,
  Wrench,
} from 'lucide-react'

import { Card, CardContent, CardHeader, CardTitle, IconTile, Segmented, cn } from '../ui'
import type { Probabilities, TurnTrace } from './routingMemoryTypes'
import {
  FEEDBACK_COLORS,
  actionColor,
  actionLabel,
  formatDuration,
  formatPercent,
  formatTokens,
  linear,
  niceTicks,
  rankedActions,
  utilityWaterfall,
  waterfallDomain,
} from './routingMemoryLayout'
import {
  FEEDBACK_ICONS,
  actionIcon,
  ruleInfo,
  sourceInfo,
  warmth,
  type SourceInfo,
} from './routingMemoryIcons'
import {
  isScored,
  turnReadings,
  unscoredReason,
  type TurnReadings,
  type UnscoredReason,
} from './routingMemoryScoring'
import { HarnessLabel, ModelLabel } from '../components/marks/BrandMarks.tsx'
import { ChartFrame, HoverTip, TipRow } from './RoutingMemoryChart'
import { CounterfactualCard, Fact } from './RoutingMemoryCounterfactual'
import { EASE_OUT } from '../components/marks/MotionNumber'
import { useElementWidth } from './useElementWidth'

const SECTION_LABEL = 'text-[11px] font-semibold uppercase tracking-[0.08em] text-subtle-foreground'

function ProbabilityBars({
  title,
  values,
  colors,
  icons,
}: {
  title: string
  values: Probabilities
  colors?: Record<string, string>
  icons?: Record<string, LucideIcon>
}) {
  const entries = Object.entries(values).sort((a, b) => b[1] - a[1])
  if (entries.length === 0) {
    return (
      <div className="flex items-baseline gap-2">
        <span className={SECTION_LABEL}>{title}</span>
        <span className="text-xs text-subtle-foreground">no answer</span>
      </div>
    )
  }
  return (
    <div className="flex flex-col gap-1">
      <div className={SECTION_LABEL}>{title}</div>
      {entries.map(([key, value], index) => {
        const Icon = icons?.[key]
        return (
          <div key={key} className="grid grid-cols-[7.5rem_1fr_2.75rem] items-center gap-2 text-xs">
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

/** Why the policy left the turn unscored: one line with its icon and reason code. */
function UnscoredNote({ reason }: { reason: UnscoredReason }) {
  const Icon = reason.icon
  return (
    <div
      role="note"
      aria-label={`Not scored: ${reason.label}`}
      className="flex items-start gap-2.5 rounded-lg border border-dashed border-border-strong bg-surface-subtle/60 px-3 py-2"
    >
      <Icon
        aria-hidden="true"
        className="mt-0.5 size-4 shrink-0 text-muted-foreground"
        strokeWidth={2}
      />
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
          <span className="text-[13px] font-medium text-foreground">{reason.label}</span>
          <code className="rounded bg-muted px-1.5 py-px font-mono text-[10.5px] text-muted-foreground">
            {reason.code}
          </code>
        </div>
        <p className="text-xs leading-5 text-muted-foreground">{reason.detail}</p>
      </div>
    </div>
  )
}

/** The continuity and feedback answers the turn's trace recorded. */
function Answers({ turn, source }: { turn: TurnTrace; source: SourceInfo }) {
  if (Object.keys(turn.continuity).length === 0 && Object.keys(turn.feedback).length === 0) {
    const Icon = source.icon
    return (
      <p className="flex items-start gap-2 text-xs leading-5 text-muted-foreground">
        <Icon aria-hidden="true" className="mt-0.5 size-3.5 shrink-0" strokeWidth={2} />
        {source.tone === 'fallback'
          ? `No continuity or feedback answer. ${source.detail}`
          : 'No continuity or feedback answer was recorded.'}
      </p>
    )
  }
  return (
    <div className="grid gap-3 @[34rem]:grid-cols-2 @[34rem]:gap-x-8">
      <ProbabilityBars title="Continuity" values={turn.continuity} />
      <ProbabilityBars
        title="Feedback"
        values={turn.feedback}
        colors={FEEDBACK_COLORS}
        icons={FEEDBACK_ICONS}
      />
    </div>
  )
}

/** Two labelled values as one fact, naming only the ones present. */
function pair(
  [first, firstValue]: [string, string],
  [second, secondValue]: [string, string],
): { label: string; value: string } | null {
  if (firstValue && secondValue)
    return { label: `${first} · ${second.toLowerCase()}`, value: `${firstValue} · ${secondValue}` }
  if (firstValue) return { label: first, value: firstValue }
  if (secondValue) return { label: second, value: secondValue }
  return null
}

/** The turn's facts that are readings, not the defaults the Router fills in. */
function TurnFacts({ turn, readings }: { turn: TurnTrace; readings: TurnReadings }) {
  const facts: { label: string; icon: LucideIcon; value: ReactNode }[] = []
  const kind = pair(['Role', turn.role], ['Type', turn.type])
  if (kind) facts.push({ ...kind, icon: Tags })
  const answers = readings.trace ? pair(['Complexity', turn.complexity], ['Pace', turn.pace]) : null
  if (answers) facts.push({ ...answers, icon: Gauge })
  if (readings.tools) {
    const tools = turn.deterministic
    facts.push(
      {
        label: 'Tool results (failed)',
        icon: Wrench,
        value: `${tools.tool_results} (${tools.tool_failures})`,
      },
      {
        label: 'Test',
        icon: FlaskConical,
        value: tools.test && tools.test !== 'none' ? tools.test : 'none',
      },
      {
        label: 'Retry · interrupt',
        icon: RotateCcw,
        value: `${tools.retry ? 'yes' : 'no'} · ${tools.interrupt ? 'yes' : 'no'}`,
      },
    )
  }
  if (readings.cache)
    facts.push({
      label: 'Cache prefix',
      icon: Database,
      value: `${formatTokens(turn.cache.prefix_tokens)} tokens`,
    })
  if (turn.turn > 1)
    facts.push({
      label: 'Idle before · TTL',
      icon: Timer,
      value: `${formatDuration(turn.gap_s)} · ${formatDuration(turn.cache.ttl_s)}`,
    })
  if (readings.cache) {
    const warm = warmth(turn.cache.p_warm_at_turn)
    facts.push({
      label: 'Warm at turn',
      icon: warm.icon,
      value: (
        <span className="inline-flex items-center gap-1.5">
          <span className="font-sans text-muted-foreground">{warm.label}</span>
          {formatPercent(turn.cache.p_warm_at_turn)}
        </span>
      ),
    })
  }
  if (facts.length === 0) return null
  return (
    <dl className="grid border-t border-border/60 pt-1.5 @[34rem]:grid-cols-2 @[34rem]:gap-x-8">
      {facts.map((fact) => (
        <Fact key={fact.label} label={fact.label} icon={fact.icon} value={fact.value} />
      ))}
    </dl>
  )
}

function TurnCard({
  turn,
  harness,
  reason,
  readings,
}: {
  turn: TurnTrace
  harness?: string
  reason: UnscoredReason | null
  readings: TurnReadings
}) {
  const source = sourceInfo(turn)
  const rule = turn.rule_fired ? ruleInfo(turn.rule_fired) : null
  const ActionIcon = actionIcon(turn.chosen)
  return (
    <Card className="gap-3">
      <CardHeader>
        <CardTitle className="flex flex-wrap items-center gap-2">
          <IconTile icon={Milestone} tone="slate" size="xs" />
          <span className="mr-0.5 text-[15px]">Turn {turn.turn}</span>
          {reason === null && turn.chosen ? (
            <Pill icon={ActionIcon} color={actionColor(turn.chosen)}>
              {actionLabel(turn.chosen)}
            </Pill>
          ) : (
            <Pill icon={CircleDot}>Not scored</Pill>
          )}
          {rule ? (
            <Pill icon={rule.icon} title={rule.detail}>
              rule: {turn.rule_fired}
            </Pill>
          ) : null}
          {readings.trace ? (
            <Pill icon={source.icon} title={source.detail}>
              {source.label}
            </Pill>
          ) : null}
        </CardTitle>
        <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
          {harness !== undefined ? <HarnessLabel harness={harness} size={14} /> : null}
          <ModelLabel
            model={turn.step.model}
            effort={turn.step.effort}
            size={14}
            className="text-foreground"
          />
        </div>
      </CardHeader>
      <CardContent className="@container flex flex-col gap-3 pt-0">
        {reason ? <UnscoredNote reason={reason} /> : null}
        {rule ? (
          <p className="flex items-start gap-2 rounded-lg bg-surface-subtle px-3 py-2 text-xs leading-5 text-muted-foreground">
            <rule.icon aria-hidden="true" className="mt-0.5 size-3.5 shrink-0 text-foreground/70" />
            {rule.detail}
          </p>
        ) : null}
        {readings.trace ? <Answers turn={turn} source={source} /> : null}
        <TurnFacts turn={turn} readings={readings} />
      </CardContent>
    </Card>
  )
}

export default function RoutingMemoryAnatomy({
  turn,
  next,
  scope,
  harness,
  recordedTurns,
}: {
  turn: TurnTrace
  /** The turn after it, whose trace read this turn's tool results. */
  next?: TurnTrace | null
  scope: string
  /** The session's harness, which sent every turn of it. */
  harness?: string
  /** The turns of the session the policy recorded, when the Router counts them. */
  recordedTurns?: number
}) {
  const scored = isScored(turn)
  const reason = unscoredReason(turn, { recordedTurns })
  const readings = turnReadings(turn, next)
  return (
    <section aria-label={`Decision at turn ${turn.turn}`} className="@container">
      <div
        className={cn(
          'grid grid-cols-1 gap-4',
          scored
            ? '@[44rem]:grid-cols-[minmax(0,1fr)_minmax(0,1.35fr)] @[88rem]:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)_minmax(0,1fr)]'
            : 'items-start @[40rem]:grid-cols-2',
        )}
      >
        <TurnCard turn={turn} harness={harness} reason={reason} readings={readings} />
        {scored ? <UtilityWaterfall turn={turn} scope={scope} /> : null}
        <CounterfactualCard
          turn={turn}
          className={scored ? '@[44rem]:col-span-2 @[88rem]:col-span-1' : undefined}
        />
      </div>
    </section>
  )
}
