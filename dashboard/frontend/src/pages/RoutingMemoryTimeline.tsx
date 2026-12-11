import { useMemo, useRef, useState, type KeyboardEvent } from 'react'

import type { SessionView, TurnTrace } from './routingMemoryTypes'
import {
  COST_PARTS,
  FEEDBACK_COLORS,
  SEGMENT_PALETTE,
  actionColor,
  actionLabel,
  categoryColors,
  effortLevel,
  formatDuration,
  formatPercent,
  formatTokens,
  formatUsd,
  interpolateCurve,
  linear,
  negativeMass,
  stepLabel,
  topAnswer,
  turnSlots,
} from './routingMemoryLayout'
import { ChartFrame, HoverTip, LegendSwatch, TipRow } from './RoutingMemoryChart'
import { useElementWidth } from './useElementWidth'

const LEFT = 136
const RIGHT = 18
const TOP = 30
const GAP = 12
const LABEL = {
  fill: 'var(--muted-foreground)',
  fontSize: 11,
  fontFamily: 'var(--font-sans)',
} as const
const TICK = {
  fill: 'var(--subtle-foreground)',
  fontSize: 10,
  fontFamily: 'var(--font-sans)',
} as const

interface Track {
  id: string
  label: string
  height: number
  y: number
}

function layoutTracks(roleRows: number): Track[] {
  const specs: [string, string, number][] = [
    ['segments', 'Task segment', 26],
    ['lanes', 'Role · type', 13 * roleRows + 22],
    ['feedback', 'Feedback', 66],
    ['confidence', 'Answer confidence', 40],
    ['cache', 'Cache', 66],
    ['utilities', 'Decision utility', 100],
    ['model', 'Model · effort', 46],
    ['cost', 'Cost per turn', 74],
  ]
  let y = TOP
  return specs.map(([id, label, height]) => {
    const track = { id, label, height, y }
    y += height + GAP
    return track
  })
}

const testLabel = (test: string | null) => (test && test !== 'none' ? test : '—')

const pathOf = (points: [number, number][]) =>
  points
    .map(([x, y], index) => `${index === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`)
    .join('')

export function TurnTip({ turn, segmentLabel }: { turn: TurnTrace; segmentLabel: string }) {
  const [continuity, pc] = topAnswer(turn.continuity)
  const [feedback, pf] = topAnswer(turn.feedback)
  return (
    <>
      <div className="mb-1 font-medium text-foreground">
        Turn {turn.turn}
        <span className="ml-2 font-normal text-muted-foreground">
          {new Date(turn.at).toLocaleTimeString()} · after {formatDuration(turn.gap_s)}
        </span>
      </div>
      <TipRow label="Segment" value={segmentLabel} />
      <TipRow label="Continuity" value={continuity ? `${continuity} ${formatPercent(pc)}` : '—'} />
      <TipRow
        label="Feedback"
        value={feedback ? `${feedback} ${formatPercent(pf)}` : '—'}
        color={FEEDBACK_COLORS[feedback as keyof typeof FEEDBACK_COLORS]}
      />
      <TipRow label="Negative mass" value={formatPercent(negativeMass(turn.feedback))} />
      <TipRow
        label="Confidence"
        value={`${formatPercent(turn.confidence)} · ${turn.source.replace('_', ' ')}`}
      />
      <TipRow
        label="Tools · test"
        value={`${turn.deterministic.tool_failures}/${turn.deterministic.tool_results} failed · ${testLabel(turn.deterministic.test)}`}
      />
      <TipRow label="Cache prefix" value={`${formatTokens(turn.cache.prefix_tokens)} tok`} />
      <TipRow label="Warm at turn" value={formatPercent(turn.cache.p_warm_at_turn)} />
      {turn.chosen ? (
        <TipRow
          label="Chosen"
          value={`${actionLabel(turn.chosen)} (+${turn.margin.toFixed(3)})`}
          color={actionColor(turn.chosen)}
        />
      ) : null}
      {turn.rule_fired ? <TipRow label="Rule" value={turn.rule_fired} /> : null}
      <TipRow label="Step" value={stepLabel(turn.step)} />
      <TipRow label="Cost" value={formatUsd(turn.cost.total)} />
    </>
  )
}

export default function RoutingMemoryTimeline({
  view,
  modelColors,
  selected,
  onSelect,
}: {
  view: SessionView
  modelColors: Map<string, string>
  selected: number | null
  onSelect: (index: number) => void
}) {
  const [wrapRef, width] = useElementWidth<HTMLDivElement>()
  const svgRef = useRef<SVGSVGElement>(null)
  const [hover, setHover] = useState<{ index: number; x: number; y: number } | null>(null)
  const { turns } = view

  const model = useMemo(() => {
    const roles = [...new Set(turns.map((turn) => turn.role))]
    const types = [...new Set(turns.map((turn) => turn.type))]
    const tracks = layoutTracks(roles.length + types.length)
    const byId = Object.fromEntries(tracks.map((track) => [track.id, track]))
    const height = tracks[tracks.length - 1].y + tracks[tracks.length - 1].height + 22
    const { slots, span } = turnSlots(turns)
    const plot = Math.max(width - LEFT - RIGHT, 120)
    const unit = plot / span
    const xOf = (center: number) => LEFT + center * unit
    const segmentColors = categoryColors(
      view.segments.map((segment) => String(segment.id)),
      SEGMENT_PALETTE,
    )
    const segmentNames = new Map(
      view.segments.map((segment) => [segment.id, `S${segment.id} · ${segment.type || 'unknown'}`]),
    )
    return {
      roles,
      types,
      tracks,
      byId,
      height,
      slots,
      unit,
      xOf,
      segmentColors,
      segmentNames,
    }
  }, [turns, view.segments, width])

  const { byId, slots, unit, xOf } = model
  const bar = Math.max(Math.min(unit * 0.64, 28), 2)
  const xs = slots.map((slot) => xOf(slot.center))

  const move = (index: number) => {
    const next = Math.max(0, Math.min(turns.length - 1, index))
    onSelect(next)
    setHover({ index: next, x: xs[next], y: TOP })
  }
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const current = selected ?? hover?.index ?? -1
    if (event.key === 'ArrowRight') move(current + 1)
    else if (event.key === 'ArrowLeft') move(current < 0 ? turns.length - 1 : current - 1)
    else if (event.key === 'Home') move(0)
    else if (event.key === 'End') move(turns.length - 1)
    else return
    event.preventDefault()
  }

  // Scales shared by the tracks.
  const feedback = byId.feedback
  const fbMid = feedback.y + feedback.height / 2
  const fbScale = linear([0, 1], [0, feedback.height / 2 - 6])
  const conf = byId.confidence
  const confY = linear([0, 1], [conf.y + conf.height - 4, conf.y + 4])
  const cache = byId.cache
  const maxPrefix = Math.max(...turns.map((turn) => turn.cache.prefix_tokens), 1)
  const prefixY = linear([0, maxPrefix], [cache.y + cache.height, cache.y + 8])
  const warmY = linear([0, 1], [cache.y + cache.height - 2, cache.y + 4])
  const util = byId.utilities
  const utilValues = turns.flatMap((turn) => [
    ...Object.values(turn.utilities).map((terms) => terms.u),
    ...(turn.hysteresis_band ?? []),
  ])
  // Before the session policy runs, turns carry no utilities.
  const scored = utilValues.length > 0
  const uMin = scored ? Math.min(...utilValues) : 0
  const uMax = scored ? Math.max(...utilValues) : 1
  const pad = (uMax - uMin) * 0.08 || 0.1
  const utilY = linear([uMin - pad, uMax + pad], [util.y + util.height - 4, util.y + 4])
  const actions = [...new Set(turns.flatMap((turn) => Object.keys(turn.utilities)))]
  const modelTrack = byId.model
  const effortY = linear([0, 4], [modelTrack.y + modelTrack.height - 3, modelTrack.y + 22])
  const cost = byId.cost
  const maxCost = Math.max(...turns.map((turn) => turn.cost.total), 1e-6)
  const costY = linear([0, maxCost], [cost.y + cost.height, cost.y + 6])

  const labelEvery = Math.max(1, Math.ceil(28 / unit))
  const tip = hover
  const tipTurn = tip ? turns[tip.index] : null

  const warmPath = (index: number) => {
    const turn = turns[index]
    const next = turns[index + 1]
    const x0 = xs[index]
    const x1 = next ? xs[index + 1] : Math.min(x0 + unit, LEFT + (width - LEFT - RIGHT))
    const seconds = next ? next.gap_s : turn.cache.ttl_s
    const points: [number, number][] = Array.from({ length: 13 }, (_, step) => {
      const t = step / 12
      return [x0 + (x1 - x0) * t, warmY(interpolateCurve(turn.cache.curve, seconds * t))]
    })
    return pathOf(points)
  }

  const legend = (
    <>
      {actions.map((action) => (
        <LegendSwatch key={action} color={actionColor(action)} label={actionLabel(action)} />
      ))}
      <span className="mx-1 text-border" aria-hidden="true">
        |
      </span>
      {COST_PARTS.map((part) => (
        <LegendSwatch key={part.key} color={part.color} label={part.label} />
      ))}
      <span className="mx-1 text-border" aria-hidden="true">
        |
      </span>
      {[...modelColors.entries()].map(([name, color]) => (
        <LegendSwatch key={name} color={color} label={name} />
      ))}
    </>
  )

  return (
    <ChartFrame
      title="Turn timeline"
      description="Every track shares the turn axis; idle gaps take space, and a gap past the cache TTL is marked."
      scope={view.summary.session_ref}
      svgRef={svgRef}
      legend={legend}
    >
      <div
        ref={wrapRef}
        className="relative w-full rounded-md outline-none focus-visible:ring-2 focus-visible:ring-ring"
        tabIndex={0}
        role="group"
        aria-label="Turn timeline. Left and right arrow keys move between turns; the selected turn opens below."
        onKeyDown={onKeyDown}
        onMouseLeave={() => setHover(null)}
      >
        <svg
          ref={svgRef}
          width={width}
          height={model.height}
          viewBox={`0 0 ${width} ${model.height}`}
          role="img"
          aria-label={`Routing memory of ${turns.length} turns`}
        >
          {/* Idle gaps, across every track. */}
          {slots.map((slot, index) =>
            slot.gapBefore > 0 ? (
              <g key={`gap-${index}`}>
                <rect
                  x={xs[index] - unit / 2 - slot.gapBefore * unit}
                  y={TOP - 6}
                  width={slot.gapBefore * unit}
                  height={model.height - TOP - 16}
                  fill={slot.idlePastTtl ? 'var(--warning)' : 'var(--muted)'}
                  fillOpacity={slot.idlePastTtl ? 0.1 : 0.45}
                />
                <text
                  x={xs[index] - unit / 2 - (slot.gapBefore * unit) / 2}
                  y={TOP - 10}
                  textAnchor="middle"
                  {...TICK}
                  fill={slot.idlePastTtl ? 'var(--warning-foreground)' : TICK.fill}
                >
                  {slot.gapBefore * unit > 34 ? `${formatDuration(turns[index].gap_s)} idle` : ''}
                </text>
              </g>
            ) : null,
          )}

          {/* Turn axis. */}
          {slots.map((_, index) =>
            index % labelEvery === 0 ? (
              <text
                key={`t-${index}`}
                x={xs[index]}
                y={model.height - 6}
                textAnchor="middle"
                {...TICK}
              >
                {turns[index].turn}
              </text>
            ) : null,
          )}
          <text x={LEFT - 10} y={model.height - 6} textAnchor="end" {...TICK}>
            Turn
          </text>

          {model.tracks.map((track) => (
            <g key={track.id}>
              <line
                x1={LEFT}
                x2={width - RIGHT}
                y1={track.y + track.height + GAP / 2}
                y2={track.y + track.height + GAP / 2}
                stroke="var(--border)"
                strokeDasharray="2 4"
              />
              <text x={LEFT - 10} y={track.y + 12} textAnchor="end" {...LABEL} fontWeight={500}>
                {track.label}
              </text>
            </g>
          ))}

          {/* 1. Task segments. */}
          {turns.map((turn, index) => {
            const color = model.segmentColors.get(String(turn.segment_id)) ?? 'var(--muted)'
            const first = index === 0 || turns[index - 1].segment_id !== turn.segment_id
            const returning = topAnswer(turn.continuity)[0].startsWith('returns')
            return (
              <g key={`seg-${index}`}>
                <rect
                  x={xs[index] - unit / 2}
                  y={byId.segments.y}
                  width={unit}
                  height={byId.segments.height - 4}
                  fill={color}
                  fillOpacity={0.28}
                />
                {first ? (
                  <rect
                    x={xs[index] - unit / 2}
                    y={byId.segments.y}
                    width={2}
                    height={byId.segments.height - 4}
                    fill={color}
                  />
                ) : null}
                {first && unit * 3 > 50 ? (
                  <text
                    x={xs[index] - unit / 2 + 6}
                    y={byId.segments.y + 15}
                    {...LABEL}
                    fill="var(--foreground)"
                  >
                    {returning ? '↩ ' : ''}
                    {model.segmentNames.get(turn.segment_id)}
                  </text>
                ) : null}
              </g>
            )
          })}

          {/* 2. Role and type swimlanes. */}
          {[...model.roles, ...model.types].map((lane, row) => {
            const y = byId.lanes.y + 18 + row * 13
            return (
              <g key={`lane-${lane}`}>
                <text x={LEFT - 10} y={y + 9} textAnchor="end" {...TICK}>
                  {lane || 'unknown'}
                </text>
                {turns.map((turn, index) =>
                  (row < model.roles.length ? turn.role : turn.type) === lane ? (
                    <rect
                      key={index}
                      x={xs[index] - bar / 2}
                      y={y + 2}
                      width={bar}
                      height={8}
                      rx={2}
                      fill={
                        row < model.roles.length ? 'var(--foreground)' : 'var(--muted-foreground)'
                      }
                      fillOpacity={row < model.roles.length ? 0.55 : 0.4}
                    />
                  ) : null,
                )}
              </g>
            )
          })}

          {/* 3. Feedback: positive up, negative (explicit, implicit) down; failures and tests marked. */}
          <line x1={LEFT} x2={width - RIGHT} y1={fbMid} y2={fbMid} stroke="var(--border-strong)" />
          {turns.map((turn, index) => {
            const positive = turn.feedback.positive ?? 0
            const explicit = turn.feedback['negative-explicit'] ?? 0
            const implicit = turn.feedback['negative-implicit'] ?? 0
            const x = xs[index] - bar / 2
            return (
              <g key={`fb-${index}`}>
                <rect
                  x={x}
                  y={fbMid - fbScale(positive)}
                  width={bar}
                  height={fbScale(positive)}
                  fill={FEEDBACK_COLORS.positive}
                />
                <rect
                  x={x}
                  y={fbMid}
                  width={bar}
                  height={fbScale(explicit)}
                  fill={FEEDBACK_COLORS['negative-explicit']}
                />
                <rect
                  x={x}
                  y={fbMid + fbScale(explicit)}
                  width={bar}
                  height={fbScale(implicit)}
                  fill={FEEDBACK_COLORS['negative-implicit']}
                />
                {turn.deterministic.tool_failures > 0 ? (
                  <text
                    x={xs[index]}
                    y={feedback.y + feedback.height - 1}
                    textAnchor="middle"
                    {...TICK}
                    fill={FEEDBACK_COLORS['negative-explicit']}
                  >
                    {'×'.repeat(Math.min(turn.deterministic.tool_failures, 3))}
                  </text>
                ) : null}
                {turn.deterministic.test === 'pass' || turn.deterministic.test === 'fail' ? (
                  <circle
                    cx={xs[index]}
                    cy={feedback.y + 4}
                    r={3}
                    fill={turn.deterministic.test === 'pass' ? FEEDBACK_COLORS.positive : 'none'}
                    stroke={
                      turn.deterministic.test === 'pass'
                        ? FEEDBACK_COLORS.positive
                        : FEEDBACK_COLORS['negative-explicit']
                    }
                    strokeWidth={1.5}
                  />
                ) : null}
              </g>
            )
          })}

          {/* 4. Answer confidence; a hollow point is the deterministic fallback. */}
          <line
            x1={LEFT}
            x2={width - RIGHT}
            y1={confY(0.5)}
            y2={confY(0.5)}
            stroke="var(--border)"
            strokeDasharray="3 3"
          />
          <path
            d={pathOf(turns.map((turn, index) => [xs[index], confY(turn.confidence)]))}
            fill="none"
            stroke="var(--foreground)"
            strokeOpacity={0.55}
            strokeWidth={1.25}
          />
          {turns.map((turn, index) => (
            <circle
              key={`cf-${index}`}
              cx={xs[index]}
              cy={confY(turn.confidence)}
              r={2.8}
              fill={turn.source === 'fallback' ? 'var(--card)' : 'var(--foreground)'}
              stroke="var(--foreground)"
              strokeWidth={1.25}
            />
          ))}

          {/* 5. Cache: prefix tokens as an area, warm probability decaying through each gap. */}
          <path
            d={`${pathOf(
              turns.flatMap(
                (turn, index) =>
                  [
                    [xs[index] - unit / 2, prefixY(turn.cache.prefix_tokens)],
                    [xs[index] + unit / 2, prefixY(turn.cache.prefix_tokens)],
                  ] as [number, number][],
              ),
            )}L${xs[xs.length - 1] + unit / 2},${cache.y + cache.height}L${xs[0] - unit / 2},${cache.y + cache.height}Z`}
            fill="#56B4E9"
            fillOpacity={0.22}
            stroke="#56B4E9"
            strokeOpacity={0.6}
          />
          {turns.map((_, index) => (
            <path
              key={`warm-${index}`}
              d={warmPath(index)}
              fill="none"
              stroke="#0072B2"
              strokeWidth={1.5}
            />
          ))}
          {turns.map((turn, index) => (
            <circle
              key={`pw-${index}`}
              cx={xs[index]}
              cy={warmY(turn.cache.p_warm_at_turn)}
              r={2.5}
              fill="#0072B2"
            />
          ))}
          <text x={LEFT - 10} y={cache.y + 26} textAnchor="end" {...TICK}>
            prefix ≤ {formatTokens(maxPrefix)}
          </text>
          <text x={LEFT - 10} y={cache.y + 39} textAnchor="end" {...TICK} fill="#0072B2">
            P(warm) 0–1
          </text>

          {/* 6. Decision utilities: a line per action, the chosen one marked, the hysteresis band shaded. */}
          {turns.map((turn, index) =>
            turn.hysteresis_band ? (
              <rect
                key={`band-${index}`}
                x={xs[index] - bar / 2}
                y={utilY(turn.hysteresis_band[1])}
                width={bar}
                height={Math.max(
                  utilY(turn.hysteresis_band[0]) - utilY(turn.hysteresis_band[1]),
                  1,
                )}
                fill={actionColor(turn.chosen)}
                fillOpacity={0.16}
              />
            ) : null,
          )}
          {actions.map((action) => (
            <path
              key={`u-${action}`}
              d={pathOf(
                turns.flatMap((turn, index) =>
                  turn.utilities[action]
                    ? [[xs[index], utilY(turn.utilities[action].u)] as [number, number]]
                    : [],
                ),
              )}
              fill="none"
              stroke={actionColor(action)}
              strokeOpacity={0.7}
              strokeWidth={1.25}
            />
          ))}
          {turns.map((turn, index) => (
            <g key={`ch-${index}`}>
              {turn.utilities[turn.chosen] ? (
                <circle
                  cx={xs[index]}
                  cy={utilY(turn.utilities[turn.chosen].u)}
                  r={3.8}
                  fill={actionColor(turn.chosen)}
                  stroke="var(--card)"
                  strokeWidth={1.5}
                />
              ) : null}
              {turn.rule_fired ? (
                <path
                  d={`M${xs[index]},${util.y + 1}l4,4l-4,4l-4,-4z`}
                  fill="var(--foreground)"
                  fillOpacity={0.7}
                >
                  <title>{turn.rule_fired}</title>
                </path>
              ) : null}
            </g>
          ))}
          {scored ? (
            <text x={LEFT - 10} y={util.y + 26} textAnchor="end" {...TICK}>
              u {(uMin - pad).toFixed(2)} – {(uMax + pad).toFixed(2)}
            </text>
          ) : (
            <text x={LEFT + 8} y={util.y + util.height / 2 + 4} {...LABEL}>
              No utilities recorded: the session policy has not scored these turns.
            </text>
          )}

          {/* 7. Model as a colour band; effort as a step plot. */}
          {turns.map((turn, index) => (
            <rect
              key={`m-${index}`}
              x={xs[index] - unit / 2}
              y={modelTrack.y}
              width={unit}
              height={14}
              fill={modelColors.get(turn.step.model) ?? 'var(--muted)'}
            />
          ))}
          <path
            d={pathOf(
              turns.flatMap(
                (turn, index) =>
                  [
                    [xs[index] - unit / 2, effortY(effortLevel(turn.step.effort))],
                    [xs[index] + unit / 2, effortY(effortLevel(turn.step.effort))],
                  ] as [number, number][],
              ),
            )}
            fill="none"
            stroke="var(--foreground)"
            strokeWidth={1.5}
          />
          <text x={LEFT - 10} y={modelTrack.y + 26} textAnchor="end" {...TICK}>
            effort none → xhigh
          </text>

          {/* 8. Cost per turn, split. */}
          {turns.map((turn, index) => {
            let base = 0
            return (
              <g key={`c-${index}`}>
                {COST_PARTS.map((part) => {
                  const value = turn.cost[part.key]
                  const y0 = costY(base)
                  base += value
                  const y1 = costY(base)
                  return (
                    <rect
                      key={part.key}
                      x={xs[index] - bar / 2}
                      y={y1}
                      width={bar}
                      height={Math.max(y0 - y1, 0)}
                      fill={part.color}
                    />
                  )
                })}
              </g>
            )
          })}
          <text x={LEFT - 10} y={cost.y + 26} textAnchor="end" {...TICK}>
            max {formatUsd(maxCost)}
          </text>

          {/* Pointer targets and highlights: never exported. */}
          <g data-export="skip">
            {selected !== null ? (
              <rect
                x={xs[selected] - unit / 2}
                y={TOP - 4}
                width={unit}
                height={model.height - TOP - 14}
                fill="none"
                stroke="var(--primary)"
                strokeWidth={1.5}
                rx={3}
              />
            ) : null}
            {hover ? (
              <rect
                x={xs[hover.index] - unit / 2}
                y={TOP - 4}
                width={unit}
                height={model.height - TOP - 14}
                fill="var(--foreground)"
                fillOpacity={0.05}
              />
            ) : null}
            {turns.map((turn, index) => (
              <rect
                key={`hit-${index}`}
                x={xs[index] - unit / 2}
                y={TOP - 6}
                width={unit}
                height={model.height - TOP}
                fill="transparent"
                onMouseMove={(event) => {
                  const box = (
                    event.currentTarget.ownerSVGElement as SVGSVGElement
                  ).getBoundingClientRect()
                  setHover({ index, x: event.clientX - box.left, y: event.clientY - box.top })
                }}
                onClick={() => onSelect(index)}
                style={{ cursor: 'pointer' }}
              >
                <title>{`Turn ${turn.turn}`}</title>
              </rect>
            ))}
          </g>
        </svg>
        {tip && tipTurn ? (
          <HoverTip x={tip.x} y={tip.y} width={width}>
            <TurnTip
              turn={tipTurn}
              segmentLabel={model.segmentNames.get(tipTurn.segment_id) ?? `S${tipTurn.segment_id}`}
            />
          </HoverTip>
        ) : null}
        <p className="sr-only" aria-live="polite">
          {selected !== null
            ? `Turn ${turns[selected].turn}: ${actionLabel(turns[selected].chosen)}, ${stepLabel(turns[selected].step)}, ${formatUsd(turns[selected].cost.total)}.`
            : ''}
        </p>
      </div>
    </ChartFrame>
  )
}
