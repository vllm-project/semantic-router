import { useRef, useState, type ReactNode } from 'react'

import { StatCard } from '../ui'
import type { FleetView } from './routingMemoryTypes'
import { formatPercent, formatUsd, groupLabel, linear, niceTicks } from './routingMemoryLayout'
import { ChartEmpty, ChartFrame, HoverTip, LegendSwatch, TipRow } from './RoutingMemoryChart'
import { useElementWidth } from './useElementWidth'

const HEIGHT = 260
const M = { left: 56, right: 14, top: 14, bottom: 34 }
const TICK = { fontSize: 10, fill: 'var(--subtle-foreground)' } as const

type Tip = { x: number; y: number; title: string; rows: [string, string, string?][] }
type Empty = { title: string; detail?: string }

function pointer(event: React.MouseEvent<SVGElement>) {
  const box = (event.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect()
  return { x: event.clientX - box.left, y: event.clientY - box.top }
}

function YAxis({
  ticks,
  y,
  width,
  format,
}: {
  ticks: number[]
  y: (v: number) => number
  width: number
  format: (v: number) => string
}) {
  return (
    <>
      {ticks.map((tick) => (
        <g key={tick}>
          <line
            x1={M.left}
            x2={width - M.right}
            y1={y(tick)}
            y2={y(tick)}
            stroke="var(--border)"
            strokeDasharray="3 4"
          />
          <text x={M.left - 8} y={y(tick) + 3} textAnchor="end" {...TICK}>
            {format(tick)}
          </text>
        </g>
      ))}
    </>
  )
}

function FleetChart({
  title,
  description,
  legend,
  label,
  empty,
  render,
}: {
  title: string
  description: string
  legend?: ReactNode
  label: string
  /** Set when the window has nothing for this chart: says so instead of drawing bare axes. */
  empty?: Empty | null
  render: (width: number, setTip: (tip: Tip | null) => void) => ReactNode
}) {
  const [wrapRef, width] = useElementWidth<HTMLDivElement>(560)
  const svgRef = useRef<SVGSVGElement>(null)
  const [tip, setTip] = useState<Tip | null>(null)
  return (
    <ChartFrame
      title={title}
      description={description}
      scope="fleet"
      svgRef={svgRef}
      legend={empty ? undefined : legend}
    >
      <div ref={wrapRef} className="relative">
        <svg
          ref={svgRef}
          onMouseLeave={() => setTip(null)}
          width={width}
          height={HEIGHT}
          viewBox={`0 0 ${width} ${HEIGHT}`}
          role="img"
          aria-label={empty ? `${label}: ${empty.title}` : label}
        >
          {empty ? (
            <ChartEmpty width={width} height={HEIGHT} title={empty.title} detail={empty.detail} />
          ) : (
            render(width, setTip)
          )}
        </svg>
        {tip ? (
          <HoverTip x={tip.x} y={tip.y} width={width}>
            <div className="mb-1 font-medium text-foreground">{tip.title}</div>
            {tip.rows.map(([name, value, color]) => (
              <TipRow key={name} label={name} value={value} color={color} />
            ))}
          </HoverTip>
        ) : null}
      </div>
    </ChartFrame>
  )
}

function Stickiness({ fleet }: { fleet: FleetView }) {
  const rows = fleet.stickiness
  return (
    <FleetChart
      title="Stickiness savings by session length"
      description="Money the cache terms saved against cache-oblivious switching, per session: median bars, p90 whiskers."
      legend={<LegendSwatch color="#0072B2" label="p50 · whisker to p90" />}
      label="Stickiness savings against session length"
      empty={
        rows.every((row) => row.savings_usd_p90 <= 0)
          ? {
              title: 'No cache savings in this window',
              detail: `${rows.reduce((sum, row) => sum + row.sessions, 0).toLocaleString()} sessions, none kept a warm cache by staying`,
            }
          : null
      }
      render={(width, setTip) => {
        const max = Math.max(...rows.map((row) => row.savings_usd_p90), 1e-6)
        const y = linear([0, max * 1.08], [HEIGHT - M.bottom, M.top])
        const band = (width - M.left - M.right) / Math.max(rows.length, 1)
        return (
          <>
            <YAxis ticks={niceTicks(0, max * 1.08, 4)} y={y} width={width} format={formatUsd} />
            {rows.map((row, index) => {
              const cx = M.left + band * index + band / 2
              const w = Math.min(band * 0.56, 48)
              const show = (event: React.MouseEvent<SVGElement>) =>
                setTip({
                  ...pointer(event),
                  title: `${row.turns_bin} turns`,
                  rows: [
                    ['Sessions', row.sessions.toLocaleString()],
                    ['p50 savings', formatUsd(row.savings_usd_p50), '#0072B2'],
                    ['p90 savings', formatUsd(row.savings_usd_p90)],
                  ],
                })
              return (
                <g key={row.turns_bin} onMouseMove={show}>
                  <rect
                    x={cx - w / 2}
                    y={y(row.savings_usd_p50)}
                    width={w}
                    height={Math.max(y(0) - y(row.savings_usd_p50), 1)}
                    fill="#0072B2"
                    rx={2}
                  />
                  <line
                    x1={cx}
                    x2={cx}
                    y1={y(row.savings_usd_p50)}
                    y2={y(row.savings_usd_p90)}
                    stroke="var(--foreground)"
                    strokeWidth={1.25}
                  />
                  <line
                    x1={cx - w / 4}
                    x2={cx + w / 4}
                    y1={y(row.savings_usd_p90)}
                    y2={y(row.savings_usd_p90)}
                    stroke="var(--foreground)"
                    strokeWidth={1.25}
                  />
                  <text x={cx} y={HEIGHT - M.bottom + 14} textAnchor="middle" {...TICK}>
                    {row.turns_bin}
                  </text>
                  <text x={cx} y={HEIGHT - M.bottom + 26} textAnchor="middle" {...TICK}>
                    n={row.sessions}
                  </text>
                </g>
              )
            })}
          </>
        )
      }}
    />
  )
}

const SWITCH_SERIES = [
  { key: 'switch_rate_per_turn', label: 'Switches', color: '#0072B2' },
  { key: 'escalations_per_turn', label: 'Escalations', color: '#E69F00' },
  { key: 'flap_rate_per_turn', label: 'Flaps', color: '#D55E00' },
] as const

function Switching({ fleet }: { fleet: FleetView }) {
  const rows = fleet.switching
  return (
    <FleetChart
      title="Switching by group"
      description="Per turn: model switches, escalations and flaps (a switch undone within the hysteresis window)."
      legend={SWITCH_SERIES.map((series) => (
        <LegendSwatch key={series.key} color={series.color} label={series.label} />
      ))}
      label="Switch, escalation and flap rates per turn by group"
      empty={
        rows.every((row) => SWITCH_SERIES.every((series) => row[series.key] <= 0))
          ? {
              title: 'No switches, escalations or flaps in this window',
              detail: rows.length
                ? `Groups: ${rows.map((row) => groupLabel(row.group)).join(', ')}`
                : undefined,
            }
          : null
      }
      render={(width, setTip) => {
        const max = Math.max(
          ...rows.flatMap((row) => SWITCH_SERIES.map((series) => row[series.key])),
          1e-6,
        )
        const y = linear([0, max * 1.1], [HEIGHT - M.bottom, M.top])
        const band = (width - M.left - M.right) / Math.max(rows.length, 1)
        const w = Math.min((band * 0.7) / SWITCH_SERIES.length, 22)
        return (
          <>
            <YAxis
              ticks={niceTicks(0, max * 1.1, 4)}
              y={y}
              width={width}
              format={(v) => formatPercent(v, 1)}
            />
            {rows.map((row, index) => {
              const start = M.left + band * index + (band - w * SWITCH_SERIES.length) / 2
              return (
                <g
                  key={row.group}
                  onMouseMove={(event) =>
                    setTip({
                      ...pointer(event),
                      title: groupLabel(row.group),
                      rows: SWITCH_SERIES.map((series) => [
                        series.label,
                        formatPercent(row[series.key], 2),
                        series.color,
                      ]),
                    })
                  }
                >
                  {SWITCH_SERIES.map((series, s) => (
                    <rect
                      key={series.key}
                      x={start + s * w}
                      y={y(row[series.key])}
                      width={w - 2}
                      height={Math.max(y(0) - y(row[series.key]), 1)}
                      fill={series.color}
                      rx={1.5}
                    />
                  ))}
                  <text
                    x={M.left + band * index + band / 2}
                    y={HEIGHT - M.bottom + 14}
                    textAnchor="middle"
                    {...TICK}
                  >
                    {groupLabel(row.group)}
                  </text>
                </g>
              )
            })}
          </>
        )
      }}
    />
  )
}

const ANSWER_COLORS: Record<string, string> = { feedback: '#D55E00', continuity: '#0072B2' }

function Calibration({ fleet }: { fleet: FleetView }) {
  const answers = [...new Set(fleet.calibration.map((row) => row.answer))]
  return (
    <FleetChart
      title="Answer calibration"
      description="The decision model's answer probability against the outcome the next turn showed; on the diagonal is perfectly calibrated. Points are sized by count."
      legend={answers.map((answer) => (
        <LegendSwatch
          key={answer}
          color={ANSWER_COLORS[answer] ?? '#999999'}
          label={
            answer === 'feedback'
              ? 'Feedback: negative'
              : answer === 'continuity'
                ? 'Continuity: continues'
                : answer
          }
        />
      ))}
      label="Reliability diagram of the feedback and continuity answers"
      empty={
        fleet.calibration.length === 0
          ? {
              title: 'No judged answers yet',
              detail: "A point needs the decision model's answer and the next turn's outcome",
            }
          : null
      }
      render={(width, setTip) => {
        const size = Math.min(width - M.left - M.right, HEIGHT - M.top - M.bottom)
        const left = M.left + (width - M.left - M.right - size) / 2
        const x = linear([0, 1], [left, left + size])
        const y = linear([0, 1], [M.top + size, M.top])
        const maxN = Math.max(...fleet.calibration.map((row) => row.n), 1)
        const ticks = [0, 0.25, 0.5, 0.75, 1]
        return (
          <>
            {ticks.map((tick) => (
              <g key={tick}>
                <line
                  x1={x(0)}
                  x2={x(1)}
                  y1={y(tick)}
                  y2={y(tick)}
                  stroke="var(--border)"
                  strokeDasharray="3 4"
                />
                <text x={x(0) - 8} y={y(tick) + 3} textAnchor="end" {...TICK}>
                  {tick}
                </text>
                <text x={x(tick)} y={M.top + size + 14} textAnchor="middle" {...TICK}>
                  {tick}
                </text>
              </g>
            ))}
            <line
              x1={x(0)}
              y1={y(0)}
              x2={x(1)}
              y2={y(1)}
              stroke="var(--muted-foreground)"
              strokeDasharray="5 4"
            />
            <text x={x(0.5)} y={M.top + size + 28} textAnchor="middle" {...TICK}>
              answer probability → observed rate
            </text>
            {answers.map((answer) => {
              const rows = fleet.calibration.filter((row) => row.answer === answer)
              const color = ANSWER_COLORS[answer] ?? '#999999'
              const points = rows.map(
                (row) => [x((row.bin_lo + row.bin_hi) / 2), y(row.observed_negative_rate)] as const,
              )
              return (
                <g key={answer}>
                  <path
                    d={points.map(([px, py], i) => `${i ? 'L' : 'M'}${px},${py}`).join('')}
                    fill="none"
                    stroke={color}
                    strokeWidth={1.5}
                  />
                  {rows.map((row, i) => (
                    <circle
                      key={i}
                      cx={points[i][0]}
                      cy={points[i][1]}
                      r={2.5 + 5 * Math.sqrt(row.n / maxN)}
                      fill={color}
                      fillOpacity={0.75}
                      stroke="var(--card)"
                      onMouseMove={(event) =>
                        setTip({
                          ...pointer(event),
                          title: `${answer} ${row.bin_lo.toFixed(1)}–${row.bin_hi.toFixed(1)}`,
                          rows: [
                            ['Observed rate', formatPercent(row.observed_negative_rate, 1), color],
                            ['Bin midpoint', formatPercent((row.bin_lo + row.bin_hi) / 2, 0)],
                            ['Turns', row.n.toLocaleString()],
                          ],
                        })
                      }
                    />
                  ))}
                </g>
              )
            })}
          </>
        )
      }}
    />
  )
}

function Regret({ fleet }: { fleet: FleetView }) {
  const rows = [...fleet.regret].sort((a, b) => a.bin_usd - b.bin_usd)
  return (
    <FleetChart
      title="Regret distribution"
      description="Per turn, the counterfactual-best cost minus the actual cost, where both arms are known to have passed (bench turns)."
      legend={
        <>
          <LegendSwatch color="#0072B2" label="Actual cheaper" />
          <LegendSwatch color="#D55E00" label="Best was cheaper" />
        </>
      }
      label="Histogram of per-turn regret in US dollars"
      empty={
        rows.length === 0
          ? {
              title: 'No turns with both arms known yet',
              detail: 'Regret is measured on bench turns',
            }
          : null
      }
      render={(width, setTip) => {
        const max = Math.max(...rows.map((row) => row.turns), 1)
        const y = linear([0, max * 1.08], [HEIGHT - M.bottom, M.top])
        const band = (width - M.left - M.right) / Math.max(rows.length, 1)
        return (
          <>
            <YAxis
              ticks={niceTicks(0, max * 1.08, 4)}
              y={y}
              width={width}
              format={(v) => v.toLocaleString()}
            />
            {rows.map((row, index) => {
              const x = M.left + band * index
              const color = row.bin_usd >= 0 ? '#0072B2' : '#D55E00'
              return (
                <g
                  key={row.bin_usd}
                  onMouseMove={(event) =>
                    setTip({
                      ...pointer(event),
                      title: `From ${formatUsd(row.bin_usd)}`,
                      rows: [['Turns', row.turns.toLocaleString(), color]],
                    })
                  }
                >
                  <rect
                    x={x + 1}
                    y={y(row.turns)}
                    width={Math.max(band - 2, 1)}
                    height={Math.max(y(0) - y(row.turns), 1)}
                    fill={color}
                    fillOpacity={0.85}
                  />
                  {index % Math.max(1, Math.ceil(rows.length / 6)) === 0 ? (
                    <text x={x + band / 2} y={HEIGHT - M.bottom + 14} textAnchor="middle" {...TICK}>
                      {formatUsd(row.bin_usd)}
                    </text>
                  ) : null}
                </g>
              )
            })}
          </>
        )
      }}
    />
  )
}

export default function RoutingMemoryFleet({ fleet }: { fleet: FleetView }) {
  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <StatCard
          label="Fallback answers"
          value={fleet.fallbacks_rate}
          format={(v) => formatPercent(v, 1)}
          hint="Turns decided on the deterministic fallback instead of the decision model's answers"
        />
        <StatCard
          label="Memory errors"
          value={fleet.memory_errors_rate}
          format={(v) => formatPercent(v, 2)}
          hint="Turns whose memory read or write failed and fell back to a fresh decision"
        />
      </div>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Stickiness fleet={fleet} />
        <Switching fleet={fleet} />
        <Calibration fleet={fleet} />
        <Regret fleet={fleet} />
      </div>
    </div>
  )
}
