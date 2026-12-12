import { useRef, useState } from 'react'
import { Link } from 'react-router-dom'

import { Badge, Card, CardContent, CardHeader, CardTitle, Segmented } from '../ui'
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
  stepLabel,
  utilityWaterfall,
  waterfallDomain,
} from './routingMemoryLayout'
import { ChartFrame, HoverTip, TipRow } from './RoutingMemoryChart'
import { useElementWidth } from './useElementWidth'

function ProbabilityBars({
  title,
  values,
  colors,
}: {
  title: string
  values: Probabilities
  colors?: Record<string, string>
}) {
  const entries = Object.entries(values).sort((a, b) => b[1] - a[1])
  return (
    <div className="flex flex-col gap-1">
      <div className="text-xs font-medium text-muted-foreground">{title}</div>
      {entries.length === 0 ? (
        <div className="text-xs text-subtle-foreground">
          No answer: the deterministic fallback decided.
        </div>
      ) : null}
      {entries.map(([key, value]) => (
        <div key={key} className="grid grid-cols-[7.5rem_1fr_3rem] items-center gap-2 text-xs">
          <span className="truncate text-foreground">{key}</span>
          <span className="h-2 overflow-hidden rounded-full bg-muted" aria-hidden="true">
            <span
              className="block h-full rounded-full"
              style={{
                width: formatPercent(value, 1),
                background: colors?.[key] ?? 'var(--primary)',
              }}
            />
          </span>
          <span className="text-right font-mono tabular-nums">{formatPercent(value)}</span>
        </div>
      ))}
    </div>
  )
}

function Fact({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-3 border-b border-border/60 py-1 text-xs last:border-0">
      <span className="text-muted-foreground">{label}</span>
      <span className="text-right font-mono tabular-nums text-foreground">{value}</span>
    </div>
  )
}

function UtilityWaterfall({ turn, scope }: { turn: TurnTrace; scope: string }) {
  const ranked = rankedActions(turn)
  const [action, setAction] = useState(turn.chosen)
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
  const breakMark = (index: number) => {
    const x0 = xOf(index) - barWidth / 2
    const yb = height - bottom - 7
    const q = barWidth / 4
    return `M${x0},${yb}l${q},-4l${q},4l${q},-4l${q},4`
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

  return (
    <ChartFrame
      title="Decision anatomy"
      description="The action's utility built up term by term; the dashed line is the runner-up, and a zigzag marks an axis that does not start at zero."
      scope={`${scope}-turn-${turn.turn}`}
      svgRef={svgRef}
    >
      <Segmented
        aria-label="Action"
        value={shown}
        onValueChange={setAction}
        options={ranked.map(([name]) => ({ value: name, label: actionLabel(name) }))}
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
                <rect
                  x={xOf(index) - barWidth / 2}
                  y={top}
                  width={barWidth}
                  height={Math.max(bottomY - top, 1)}
                  fill={step.value >= 0 ? '#009E73' : '#D55E00'}
                  fillOpacity={0.9}
                  onMouseMove={(event) => {
                    const box = (
                      event.currentTarget.ownerSVGElement as SVGSVGElement
                    ).getBoundingClientRect()
                    setHover({ index, x: event.clientX - box.left, y: event.clientY - box.top })
                  }}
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
          <rect
            x={xOf(steps.length) - barWidth / 2}
            y={y(Math.max(terms.u, clip(0)))}
            width={barWidth}
            height={Math.max(Math.abs(y(clip(0)) - y(terms.u)), 1)}
            fill={actionColor(shown)}
            onMouseMove={(event) => {
              const box = (
                event.currentTarget.ownerSVGElement as SVGSVGElement
              ).getBoundingClientRect()
              setHover({
                index: steps.length,
                x: event.clientX - box.left,
                y: event.clientY - box.top,
              })
            }}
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
                  value={terms.u.toFixed(4)}
                  color={actionColor(shown)}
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

export default function RoutingMemoryAnatomy({ turn, scope }: { turn: TurnTrace; scope: string }) {
  const cf = turn.counterfactual
  return (
    <section
      aria-label={`Decision at turn ${turn.turn}`}
      className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)_minmax(0,1fr)]"
    >
      <Card className="gap-3">
        <CardHeader>
          <CardTitle className="flex flex-wrap items-center gap-2">
            Turn {turn.turn}
            {turn.chosen ? (
              <Badge style={{ background: actionColor(turn.chosen), color: '#fff' }}>
                {actionLabel(turn.chosen)}
              </Badge>
            ) : (
              <Badge tone="outline">not scored</Badge>
            )}
            {turn.rule_fired ? <Badge tone="outline">rule: {turn.rule_fired}</Badge> : null}
            {turn.source === 'fallback' ? <Badge tone="outline">fallback answers</Badge> : null}
          </CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          <ProbabilityBars title="Continuity" values={turn.continuity} />
          <ProbabilityBars title="Feedback" values={turn.feedback} colors={FEEDBACK_COLORS} />
          <div>
            <Fact label="Role · type" value={`${turn.role} · ${turn.type}`} />
            <Fact label="Complexity · pace" value={`${turn.complexity} · ${turn.pace}`} />
            <Fact
              label="Tool results (failed)"
              value={`${turn.deterministic.tool_results} (${turn.deterministic.tool_failures})`}
            />
            <Fact
              label="Test"
              value={
                turn.deterministic.test && turn.deterministic.test !== 'none'
                  ? turn.deterministic.test
                  : '—'
              }
            />
            <Fact
              label="Retry · interrupt"
              value={`${turn.deterministic.retry ? 'yes' : 'no'} · ${turn.deterministic.interrupt ? 'yes' : 'no'}`}
            />
            <Fact label="Cache prefix" value={`${formatTokens(turn.cache.prefix_tokens)} tokens`} />
            <Fact
              label="Idle before · TTL"
              value={`${formatDuration(turn.gap_s)} · ${formatDuration(turn.cache.ttl_s)}`}
            />
            <Fact label="Warm at turn" value={formatPercent(turn.cache.p_warm_at_turn)} />
          </div>
        </CardContent>
      </Card>
      {Object.keys(turn.utilities).length > 0 ? (
        <UtilityWaterfall key={turn.turn} turn={turn} scope={scope} />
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
          <CardTitle>Counterfactual</CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          <table className="w-full text-xs">
            <caption className="sr-only">
              This turn's cost against the counterfactual policies
            </caption>
            <thead>
              <tr className="text-muted-foreground">
                <th scope="col" className="py-1 text-left font-medium">
                  Policy
                </th>
                <th scope="col" className="py-1 text-left font-medium">
                  Step
                </th>
                <th scope="col" className="py-1 text-right font-medium">
                  Cost
                </th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              <tr className="border-t border-border/60">
                <th scope="row" className="py-1 text-left font-sans font-medium">
                  Actual
                </th>
                <td className="py-1">{stepLabel(turn.step)}</td>
                <td className="py-1 text-right">{formatUsd(turn.cost.total)}</td>
              </tr>
              <tr className="border-t border-border/60">
                <th
                  scope="row"
                  className="py-1 text-left font-sans font-normal text-muted-foreground"
                >
                  Always keep
                </th>
                <td className="py-1">{stepLabel(cf.always_keep.step)}</td>
                <td className="py-1 text-right">{formatUsd(cf.always_keep.cost)}</td>
              </tr>
              <tr className="border-t border-border/60">
                <th
                  scope="row"
                  className="py-1 text-left font-sans font-normal text-muted-foreground"
                >
                  Always best
                </th>
                <td className="py-1">{stepLabel(cf.always_best.step)}</td>
                <td className="py-1 text-right">{formatUsd(cf.always_best.cost)}</td>
              </tr>
            </tbody>
          </table>
          <div>
            <Fact label="Margin over runner-up" value={turn.margin.toFixed(4)} />
            <Fact label="Requests" value={turn.requests} />
            <Fact
              label="Uncached · read"
              value={`${formatUsd(turn.cost.uncached)} · ${formatUsd(turn.cost.cache_read)}`}
            />
            <Fact
              label="Write · output"
              value={`${formatUsd(turn.cost.cache_write)} · ${formatUsd(turn.cost.output)}`}
            />
            <Fact
              label="Outcome"
              value={
                turn.outcome
                  ? turn.outcome.session_end
                    ? 'session ended'
                    : `${turn.outcome.feedback ?? '—'}${turn.outcome.tool_failures ? `, ${turn.outcome.tool_failures} tool failures` : ''}${turn.outcome.test ? `, test ${turn.outcome.test}` : ''}`
                  : 'pending'
              }
            />
          </div>
          {turn.replay_ids.length ? (
            <div className="flex flex-col gap-1 text-xs">
              <span className="text-muted-foreground">Replay records</span>
              <div className="flex flex-wrap gap-2">
                {turn.replay_ids.map((id) => (
                  <Link
                    key={id}
                    to={`/observe/requests/${encodeURIComponent(id)}`}
                    className="font-mono text-primary underline-offset-4 hover:underline"
                  >
                    {id}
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
