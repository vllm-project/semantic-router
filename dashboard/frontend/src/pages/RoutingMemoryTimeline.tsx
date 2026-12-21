import {
  memo,
  useDeferredValue,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactNode,
} from 'react'
import { motion, useReducedMotion } from 'framer-motion'
import type { LucideIcon } from 'lucide-react'
import {
  CircleDollarSign,
  Cpu,
  DatabaseZap,
  FlaskConical,
  FlaskConicalOff,
  Layers,
  MessagesSquare,
  Server,
  Sigma,
  Signpost,
  Snowflake,
  Tags,
  Target,
  Undo2,
  Wrench,
} from 'lucide-react'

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
  clampWindow,
  initialWindow,
  interpolateCurve,
  linear,
  nearestIndex,
  negativeMass,
  runsOf,
  stepLabel,
  topAnswer,
  turnSlots,
  windowShowing,
  WINDOW_TURNS,
  type TurnWindow,
} from './routingMemoryLayout'
import { actionIcon, ruleInfo, sourceInfo, warmth } from './routingMemoryIcons'
import { isOnPrem } from '../components/marks/brandMarks'
import { ModelLabel, ModelMark } from '../components/marks/BrandMarks.tsx'
import { useModelProviders } from '../components/marks/modelProviders'
import { ChartFrame, HoverTip, LegendGroup, LegendSwatch, TipRow } from './RoutingMemoryChart'
import RoutingMemoryMinimap from './RoutingMemoryMinimap'
import { EASE_OUT } from '../components/marks/MotionNumber'
import { useElementWidth } from './useElementWidth'

const LEFT = 158
const RIGHT = 16
const TOP = 30
const GAP = 10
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
  icon: LucideIcon
  height: number
  y: number
}

function layoutTracks(roleRows: number): Track[] {
  const specs: [string, string, LucideIcon, number][] = [
    ['segments', 'Task segment', Layers, 28],
    ['lanes', 'Role · type', Tags, 13 * roleRows + 22],
    ['feedback', 'Feedback', MessagesSquare, 66],
    ['confidence', 'Answer confidence', Target, 44],
    ['cache', 'Cache', DatabaseZap, 66],
    ['utilities', 'Decision utility', Sigma, 96],
    ['decision', 'Decision', Signpost, 30],
    ['model', 'Model · effort', Cpu, 50],
    ['cost', 'Cost per turn', CircleDollarSign, 74],
  ]
  let y = TOP
  return specs.map(([id, label, icon, height]) => {
    const track = { id, label, icon, height, y }
    y += height + GAP
    return track
  })
}

const testLabel = (test: string | null) => (test && test !== 'none' ? test : '—')

const pathOf = (points: [number, number][]) =>
  points
    .map(([x, y], index) => `${index === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`)
    .join('')

function Glyph({
  icon: Icon,
  x,
  y,
  size,
  color,
  strokeWidth = 2,
}: {
  icon: LucideIcon
  x: number
  y: number
  size: number
  color: string
  strokeWidth?: number
}) {
  return (
    <Icon
      x={x - size / 2}
      y={y - size / 2}
      width={size}
      height={size}
      color={color}
      strokeWidth={strokeWidth}
      aria-hidden="true"
    />
  )
}

export function TurnTip({ turn, segmentLabel }: { turn: TurnTrace; segmentLabel: string }) {
  const [continuity, pc] = topAnswer(turn.continuity)
  const [feedback, pf] = topAnswer(turn.feedback)
  const source = sourceInfo(turn)
  const warm = warmth(turn.cache.p_warm_at_turn)
  const ActionIcon = actionIcon(turn.chosen)
  const rule = turn.rule_fired ? ruleInfo(turn.rule_fired) : null
  return (
    <>
      <div className="mb-1.5 flex items-baseline justify-between gap-3 font-medium text-foreground">
        <span>Turn {turn.turn}</span>
        <span className="font-normal text-muted-foreground">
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
        icon={source.icon}
        value={`${formatPercent(turn.confidence)} · ${source.label}`}
      />
      <TipRow
        label="Tools · test"
        value={`${turn.deterministic.tool_failures}/${turn.deterministic.tool_results} failed · ${testLabel(turn.deterministic.test)}`}
      />
      <TipRow label="Cache prefix" value={`${formatTokens(turn.cache.prefix_tokens)} tok`} />
      <TipRow
        label="Warm at turn"
        icon={warm.icon}
        iconColor={warm.color}
        value={`${formatPercent(turn.cache.p_warm_at_turn)} · ${warm.label}`}
      />
      {turn.chosen ? (
        <TipRow
          label="Chosen"
          icon={ActionIcon}
          iconColor={actionColor(turn.chosen)}
          value={actionLabel(turn.chosen)}
        />
      ) : null}
      {turn.chosen ? (
        <TipRow
          label="Margin over keep"
          value={`${turn.margin >= 0 ? '+' : '−'}${Math.abs(turn.margin).toFixed(4)}`}
        />
      ) : null}
      {rule ? <TipRow label="Rule" icon={rule.icon} value={rule.label} /> : null}
      <TipRow
        label="Step"
        value={<ModelLabel model={turn.step.model} effort={turn.step.effort} size={12} />}
      />
      <TipRow label="Cost" value={formatUsd(turn.cost.total)} />
    </>
  )
}

interface Geometry {
  shown: TurnTrace[]
  offset: number
  tracks: Track[]
  byId: Record<string, Track>
  height: number
  width: number
  unit: number
  xs: number[]
  gaps: { x: number; width: number; label: string; pastTtl: boolean }[]
  roles: string[]
  types: string[]
  segmentColors: Map<string, string>
  segmentNames: Map<number, string>
  maxPrefix: number
  maxCost: number
  utilRange: [number, number] | null
  actions: string[]
}

function useGeometry(view: SessionView, window: TurnWindow, width: number): Geometry {
  const { turns, segments } = view
  return useMemo(() => {
    const roles = [...new Set(turns.map((turn) => turn.role))]
    const types = [...new Set(turns.map((turn) => turn.type))]
    const tracks = layoutTracks(roles.length + types.length)
    const byId = Object.fromEntries(tracks.map((track) => [track.id, track]))
    const last = tracks[tracks.length - 1]
    const height = last.y + last.height + 22
    const shown = turns.slice(window.start, window.end)
    const { slots, span } = turnSlots(shown)
    const plot = Math.max(width - LEFT - RIGHT, 120)
    const unit = plot / span
    const xs = slots.map((slot) => LEFT + slot.center * unit)
    const gaps = slots
      .filter((slot) => slot.gapBefore > 0)
      .map((slot) => ({
        x: xs[slot.index] - unit / 2 - slot.gapBefore * unit,
        width: slot.gapBefore * unit,
        label: `${formatDuration(shown[slot.index].gap_s)} idle`,
        pastTtl: slot.idlePastTtl,
      }))
    const utilValues = turns.flatMap((turn) => [
      ...Object.values(turn.utilities).map((terms) => terms.u),
      ...(turn.hysteresis_band ?? []),
    ])
    return {
      shown,
      offset: window.start,
      tracks,
      byId,
      height,
      width,
      unit,
      xs,
      gaps,
      roles,
      types,
      segmentColors: categoryColors(
        segments.map((segment) => String(segment.id)),
        SEGMENT_PALETTE,
      ),
      segmentNames: new Map(
        segments.map((segment) => [segment.id, `S${segment.id} · ${segment.type || 'unknown'}`]),
      ),
      maxPrefix: Math.max(...turns.map((turn) => turn.cache.prefix_tokens), 1),
      maxCost: Math.max(...turns.map((turn) => turn.cost.total), 1e-6),
      utilRange: utilValues.length ? [Math.min(...utilValues), Math.max(...utilValues)] : null,
      actions: [...new Set(turns.flatMap((turn) => Object.keys(turn.utilities)))],
    }
  }, [turns, segments, window.start, window.end, width])
}

/** Everything drawn from the data: it redraws when the window or the width changes, never on hover. */
const TimelineLayers = memo(function TimelineLayers({
  geometry: g,
  modelColors,
  providers,
  reduced,
  clipId,
  gradientId,
}: {
  geometry: Geometry
  modelColors: Map<string, string>
  providers: Record<string, string>
  reduced: boolean
  clipId: string
  gradientId: string
}) {
  const { shown, byId, xs, unit, width } = g
  const bar = Math.max(Math.min(unit * 0.62, 28), 2)
  const roomy = unit >= 20
  const right = width - RIGHT

  const feedback = byId.feedback
  const fbMid = feedback.y + feedback.height / 2
  const fbScale = linear([0, 1], [0, feedback.height / 2 - 7])
  const conf = byId.confidence
  const confY = linear([0, 1], [conf.y + conf.height - 5, conf.y + 6])
  const cache = byId.cache
  const prefixY = linear([0, g.maxPrefix], [cache.y + cache.height, cache.y + 8])
  const warmY = linear([0, 1], [cache.y + cache.height - 2, cache.y + 4])
  const util = byId.utilities
  const [uMin, uMax] = g.utilRange ?? [0, 1]
  const pad = (uMax - uMin) * 0.08 || 0.1
  const utilY = linear([uMin - pad, uMax + pad], [util.y + util.height - 4, util.y + 4])
  const decision = byId.decision
  const modelTrack = byId.model
  const bandHeight = 18
  const effortY = linear(
    [0, 4],
    [modelTrack.y + modelTrack.height - 3, modelTrack.y + bandHeight + 6],
  )
  const cost = byId.cost
  const costY = linear([0, g.maxCost], [cost.y + cost.height, cost.y + 6])
  const segmentRuns = runsOf(shown, (turn) => turn.segment_id)
  const modelRuns = runsOf(shown, (turn) => turn.step.model)
  const runX = (first: number, last: number) => [xs[first] - unit / 2, xs[last] + unit / 2] as const

  const warmPath = (index: number) => {
    const turn = shown[index]
    const next = shown[index + 1]
    const x0 = xs[index]
    const x1 = next ? xs[index + 1] : Math.min(x0 + unit, right)
    const seconds = next ? next.gap_s : turn.cache.ttl_s
    const points: [number, number][] = Array.from({ length: 13 }, (_, step) => {
      const t = step / 12
      return [x0 + (x1 - x0) * t, warmY(interpolateCurve(turn.cache.curve, seconds * t))]
    })
    return pathOf(points)
  }

  // CSS entrances run off the main thread; none at all with reduced motion.
  const enter = (order: number) =>
    reduced
      ? {}
      : {
          className:
            'animate-in fade-in-0 slide-in-from-bottom-1 fill-mode-backwards duration-500 ease-out',
          style: { animationDelay: `${120 + order * 60}ms` },
        }

  const tracks: Record<string, ReactNode> = {
    segments: segmentRuns.map((run) => {
      const turn = shown[run.first]
      const color = g.segmentColors.get(String(turn.segment_id)) ?? 'var(--muted)'
      const [x0, x1] = runX(run.first, run.last)
      const returning = topAnswer(turn.continuity)[0].startsWith('returns')
      const label = g.segmentNames.get(turn.segment_id) ?? `S${turn.segment_id}`
      return (
        <g key={`seg-${turn.turn}`}>
          <rect
            x={x0 + 1}
            y={byId.segments.y}
            width={Math.max(x1 - x0 - 2, 1)}
            height={byId.segments.height - 6}
            rx={5}
            fill={color}
            fillOpacity={0.26}
            stroke={color}
            strokeOpacity={0.7}
          />
          <rect
            x={x0 + 1}
            y={byId.segments.y}
            width={3}
            height={byId.segments.height - 6}
            rx={1.5}
            fill={color}
          />
          {x1 - x0 > 64 ? (
            <g>
              {returning ? (
                <Glyph
                  icon={Undo2}
                  x={x0 + 14}
                  y={byId.segments.y + 11}
                  size={11}
                  color="var(--foreground)"
                />
              ) : null}
              <text
                x={x0 + (returning ? 23 : 10)}
                y={byId.segments.y + 15}
                {...LABEL}
                fill="var(--foreground)"
              >
                {label}
              </text>
            </g>
          ) : null}
        </g>
      )
    }),
    lanes: [...g.roles, ...g.types].map((lane, row) => {
      const y = byId.lanes.y + 18 + row * 13
      const isRole = row < g.roles.length
      return (
        <g key={`lane-${lane}-${row}`}>
          {shown.map((turn, index) =>
            (isRole ? turn.role : turn.type) === lane ? (
              <rect
                key={turn.turn}
                x={xs[index] - bar / 2}
                y={y + 2}
                width={bar}
                height={8}
                rx={2.5}
                fill={isRole ? 'var(--foreground)' : 'var(--muted-foreground)'}
                fillOpacity={isRole ? 0.55 : 0.4}
              />
            ) : null,
          )}
        </g>
      )
    }),
    feedback: (
      <>
        <line x1={LEFT} x2={right} y1={fbMid} y2={fbMid} stroke="var(--border-strong)" />
        {shown.map((turn, index) => {
          const positive = turn.feedback.positive ?? 0
          const explicit = turn.feedback['negative-explicit'] ?? 0
          const implicit = turn.feedback['negative-implicit'] ?? 0
          const x = xs[index] - bar / 2
          const test = turn.deterministic.test
          return (
            <g key={`fb-${turn.turn}`}>
              <rect
                x={x}
                y={fbMid - fbScale(positive)}
                width={bar}
                height={fbScale(positive)}
                rx={1.5}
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
                roomy ? (
                  <g>
                    <Glyph
                      icon={Wrench}
                      x={xs[index] - 4}
                      y={feedback.y + feedback.height - 5}
                      size={9}
                      color={FEEDBACK_COLORS['negative-explicit']}
                      strokeWidth={2.4}
                    />
                    <text
                      x={xs[index] + 2}
                      y={feedback.y + feedback.height - 1}
                      {...TICK}
                      fill={FEEDBACK_COLORS['negative-explicit']}
                    >
                      {turn.deterministic.tool_failures}
                    </text>
                  </g>
                ) : (
                  <text
                    x={xs[index]}
                    y={feedback.y + feedback.height - 1}
                    textAnchor="middle"
                    {...TICK}
                    fill={FEEDBACK_COLORS['negative-explicit']}
                  >
                    {'×'.repeat(Math.min(turn.deterministic.tool_failures, 3))}
                  </text>
                )
              ) : null}
              {test === 'pass' || test === 'fail' ? (
                roomy ? (
                  <Glyph
                    icon={test === 'pass' ? FlaskConical : FlaskConicalOff}
                    x={xs[index]}
                    y={feedback.y + 5}
                    size={10}
                    color={
                      test === 'pass'
                        ? FEEDBACK_COLORS.positive
                        : FEEDBACK_COLORS['negative-explicit']
                    }
                    strokeWidth={2.4}
                  />
                ) : (
                  <circle
                    cx={xs[index]}
                    cy={feedback.y + 4}
                    r={3}
                    fill={test === 'pass' ? FEEDBACK_COLORS.positive : 'none'}
                    stroke={
                      test === 'pass'
                        ? FEEDBACK_COLORS.positive
                        : FEEDBACK_COLORS['negative-explicit']
                    }
                    strokeWidth={1.5}
                  />
                )
              ) : null}
            </g>
          )
        })}
      </>
    ),
    confidence: (
      <>
        <line
          x1={LEFT}
          x2={right}
          y1={confY(0.5)}
          y2={confY(0.5)}
          stroke="var(--border)"
          strokeDasharray="3 3"
        />
        <motion.path
          d={pathOf(shown.map((turn, index) => [xs[index], confY(turn.confidence)]))}
          fill="none"
          stroke="var(--foreground)"
          strokeOpacity={0.55}
          strokeWidth={1.4}
          strokeLinejoin="round"
          {...(reduced
            ? { initial: false }
            : {
                initial: { pathLength: 0 },
                animate: { pathLength: 1 },
                transition: { delay: 0.35, duration: 0.9, ease: EASE_OUT },
              })}
        />
        {shown.map((turn, index) => {
          const source = sourceInfo(turn)
          const y = confY(turn.confidence)
          return (
            <g key={`cf-${turn.turn}`}>
              <circle
                cx={xs[index]}
                cy={y}
                r={2.9}
                fill={turn.source === 'system_one' ? 'var(--foreground)' : 'var(--card)'}
                stroke="var(--foreground)"
                strokeWidth={1.3}
                strokeDasharray={turn.source === 'unrecorded' ? '1.5 1.5' : undefined}
              />
              {roomy && source.tone === 'fallback' ? (
                <Glyph
                  icon={source.icon}
                  x={xs[index]}
                  y={Math.max(y - 10, conf.y + 3)}
                  size={10}
                  color="var(--warning-foreground)"
                  strokeWidth={2.2}
                />
              ) : null}
            </g>
          )
        })}
      </>
    ),
    cache: (
      <>
        <defs>
          <linearGradient id={gradientId} x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="#56B4E9" stopOpacity={0.42} />
            <stop offset="100%" stopColor="#56B4E9" stopOpacity={0.04} />
          </linearGradient>
        </defs>
        <path
          d={`${pathOf(
            shown.flatMap(
              (turn, index) =>
                [
                  [xs[index] - unit / 2, prefixY(turn.cache.prefix_tokens)],
                  [xs[index] + unit / 2, prefixY(turn.cache.prefix_tokens)],
                ] as [number, number][],
            ),
          )}L${xs[xs.length - 1] + unit / 2},${cache.y + cache.height}L${xs[0] - unit / 2},${cache.y + cache.height}Z`}
          fill={`url(#${gradientId})`}
          stroke="#56B4E9"
          strokeOpacity={0.75}
        />
        {shown.map((turn, index) => (
          <path
            key={`warm-${turn.turn}`}
            d={warmPath(index)}
            fill="none"
            stroke="#0072B2"
            strokeWidth={1.6}
          />
        ))}
        {shown.map((turn, index) => (
          <circle
            key={`pw-${turn.turn}`}
            cx={xs[index]}
            cy={warmY(turn.cache.p_warm_at_turn)}
            r={2.6}
            fill="#0072B2"
            stroke="var(--card)"
            strokeWidth={1}
          />
        ))}
      </>
    ),
    utilities: (
      <>
        {shown.map((turn, index) =>
          turn.hysteresis_band ? (
            <rect
              key={`band-${turn.turn}`}
              x={xs[index] - bar / 2}
              y={utilY(turn.hysteresis_band[1])}
              width={bar}
              height={Math.max(utilY(turn.hysteresis_band[0]) - utilY(turn.hysteresis_band[1]), 1)}
              fill={actionColor(turn.chosen)}
              fillOpacity={0.16}
            />
          ) : null,
        )}
        {g.actions.map((action) => {
          // A line only joins consecutive turns that offered the action; a lone value is a dot.
          const runs = runsOf(shown, (turn) => (turn.utilities[action] ? 1 : 0)).filter(
            (run) => shown[run.first].utilities[action],
          )
          const point = (index: number): [number, number] => [
            xs[index],
            utilY(shown[index].utilities[action].u),
          ]
          return (
            <g key={`u-${action}`} stroke={actionColor(action)} fill={actionColor(action)}>
              <path
                d={runs
                  .filter((run) => run.last > run.first)
                  .map((run) =>
                    pathOf(
                      Array.from({ length: run.last - run.first + 1 }, (_, k) =>
                        point(run.first + k),
                      ),
                    ),
                  )
                  .join('')}
                fill="none"
                strokeOpacity={0.72}
                strokeWidth={1.3}
                strokeLinejoin="round"
              />
              {runs
                .filter((run) => run.last === run.first)
                .map((run) => {
                  const [cx, cy] = point(run.first)
                  return (
                    <circle
                      key={run.first}
                      cx={cx}
                      cy={cy}
                      r={1.8}
                      stroke="none"
                      fillOpacity={0.8}
                    />
                  )
                })}
            </g>
          )
        })}
        {shown.map((turn, index) => (
          <g key={`ch-${turn.turn}`}>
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
              roomy ? (
                <Glyph
                  icon={ruleInfo(turn.rule_fired).icon}
                  x={xs[index]}
                  y={util.y + 6}
                  size={11}
                  color="var(--foreground)"
                />
              ) : (
                <path
                  d={`M${xs[index]},${util.y + 1}l4,4l-4,4l-4,-4z`}
                  fill="var(--foreground)"
                  fillOpacity={0.7}
                >
                  <title>{turn.rule_fired}</title>
                </path>
              )
            ) : null}
          </g>
        ))}
        {g.utilRange ? null : (
          <text x={LEFT + 8} y={util.y + util.height / 2 + 4} {...LABEL}>
            No utilities recorded: the session policy has not scored these turns.
          </text>
        )}
      </>
    ),
    decision: shown.map((turn, index) => {
      const cy = decision.y + decision.height / 2 - 2
      const r = Math.max(Math.min(unit * 0.34, 9.5), 3)
      if (!turn.chosen)
        return (
          <circle
            key={`d-${turn.turn}`}
            cx={xs[index]}
            cy={cy}
            r={Math.min(r, 5)}
            fill="none"
            stroke="var(--subtle-foreground)"
            strokeDasharray="2 2"
          />
        )
      const color = actionColor(turn.chosen)
      const rule = turn.rule_fired ? ruleInfo(turn.rule_fired) : null
      return (
        <g key={`d-${turn.turn}`}>
          <circle
            cx={xs[index]}
            cy={cy}
            r={r}
            fill={color}
            stroke="var(--card)"
            strokeWidth={1.5}
          />
          {r >= 7.5 ? (
            <Glyph
              icon={actionIcon(turn.chosen)}
              x={xs[index]}
              y={cy}
              size={r * 1.15}
              color="#ffffff"
              strokeWidth={2.4}
            />
          ) : null}
          {rule ? (
            r >= 7.5 ? (
              <g>
                <circle
                  cx={xs[index] + r * 0.8}
                  cy={cy - r * 0.8}
                  r={5.5}
                  fill="var(--card)"
                  stroke="var(--border-strong)"
                />
                <Glyph
                  icon={rule.icon}
                  x={xs[index] + r * 0.8}
                  y={cy - r * 0.8}
                  size={7.5}
                  color="var(--foreground)"
                  strokeWidth={2.6}
                />
              </g>
            ) : (
              <circle
                cx={xs[index]}
                cy={cy}
                r={r + 2}
                fill="none"
                stroke="var(--foreground)"
                strokeOpacity={0.6}
                strokeWidth={1}
              />
            )
          ) : null}
        </g>
      )
    }),
    model: (
      <>
        {modelRuns.map((run) => {
          const turn = shown[run.first]
          const [x0, x1] = runX(run.first, run.last)
          const runWidth = x1 - x0
          const color = modelColors.get(turn.step.model) ?? 'var(--muted)'
          const onPrem = isOnPrem(turn.step.model, providers)
          return (
            <g key={`m-${turn.turn}`}>
              <rect
                x={x0 + 0.5}
                y={modelTrack.y}
                width={Math.max(runWidth - 1, 1)}
                height={bandHeight}
                rx={4}
                fill={color}
              />
              {runWidth >= 24 ? (
                <g>
                  <rect
                    x={x0 + 3}
                    y={modelTrack.y + 2}
                    width={14}
                    height={14}
                    rx={3.5}
                    fill="var(--card)"
                  />
                  <ModelMark
                    model={turn.step.model}
                    size={11}
                    x={x0 + 4.5}
                    y={modelTrack.y + 3.5}
                  />
                  {onPrem && runWidth >= 44 ? (
                    <g>
                      <rect
                        x={x0 + 19}
                        y={modelTrack.y + 2}
                        width={14}
                        height={14}
                        rx={3.5}
                        fill="var(--card)"
                      />
                      <Server
                        x={x0 + 21}
                        y={modelTrack.y + 4}
                        width={10}
                        height={10}
                        strokeWidth={2.4}
                        color="var(--muted-foreground)"
                        aria-hidden="true"
                      />
                    </g>
                  ) : null}
                </g>
              ) : null}
            </g>
          )
        })}
        <path
          d={pathOf(
            shown.flatMap(
              (turn, index) =>
                [
                  [xs[index] - unit / 2, effortY(effortLevel(turn.step.effort))],
                  [xs[index] + unit / 2, effortY(effortLevel(turn.step.effort))],
                ] as [number, number][],
            ),
          )}
          fill="none"
          stroke="var(--foreground)"
          strokeWidth={1.6}
          strokeLinejoin="round"
        />
      </>
    ),
    cost: (
      <>
        {shown.map((turn, index) => {
          let base = 0
          return (
            <g key={`c-${turn.turn}`}>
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
      </>
    ),
  }

  // The label column sits outside the draw-in clip.
  const columnLabels = (
    <>
      {[...g.roles, ...g.types].map((lane, row) => (
        <text
          key={`lane-label-${row}`}
          x={LEFT - 10}
          y={byId.lanes.y + 27 + row * 13}
          textAnchor="end"
          {...TICK}
        >
          {lane || 'unknown'}
        </text>
      ))}
      <text x={LEFT - 10} y={cache.y + 26} textAnchor="end" {...TICK}>
        prefix ≤ {formatTokens(g.maxPrefix)}
      </text>
      <text x={LEFT - 10} y={cache.y + 39} textAnchor="end" {...TICK} fill="#0072B2">
        P(warm) 0–1
      </text>
      {g.utilRange ? (
        <text x={LEFT - 10} y={util.y + 26} textAnchor="end" {...TICK}>
          u {(uMin - pad).toFixed(2)} – {(uMax + pad).toFixed(2)}
        </text>
      ) : null}
      <text x={LEFT - 10} y={modelTrack.y + 28} textAnchor="end" {...TICK}>
        effort none → xhigh
      </text>
      <text x={LEFT - 10} y={cost.y + 26} textAnchor="end" {...TICK}>
        max {formatUsd(g.maxCost)}
      </text>
    </>
  )

  return (
    <>
      <defs>
        <clipPath id={clipId}>
          <motion.rect
            x={LEFT - 12}
            y={0}
            height={g.height}
            {...(reduced
              ? { initial: false, width: width - LEFT + 12 }
              : {
                  initial: { width: 0 },
                  animate: { width: width - LEFT + 12 },
                  transition: { duration: 1.05, ease: EASE_OUT },
                })}
          />
        </clipPath>
      </defs>

      {/* Task segments as faint bands behind every track. */}
      {segmentRuns.length > 1
        ? segmentRuns.map((run) => {
            const [x0, x1] = runX(run.first, run.last)
            return (
              <rect
                key={`band-${shown[run.first].turn}`}
                x={x0}
                y={TOP - 4}
                width={x1 - x0}
                height={g.height - TOP - 18}
                fill={g.segmentColors.get(String(shown[run.first].segment_id)) ?? 'transparent'}
                fillOpacity={0.05}
              />
            )
          })
        : null}

      {/* Idle gaps, across every track; one past the cache TTL is marked. */}
      {g.gaps.map((gap, index) => (
        <g key={`gap-${index}`}>
          <rect
            x={gap.x}
            y={TOP - 6}
            width={gap.width}
            height={g.height - TOP - 16}
            fill={gap.pastTtl ? 'var(--warning)' : 'var(--muted)'}
            fillOpacity={gap.pastTtl ? 0.1 : 0.45}
          />
          {gap.width > 46 ? (
            <g>
              {gap.pastTtl ? (
                <Glyph
                  icon={Snowflake}
                  x={gap.x + gap.width / 2 - 24}
                  y={TOP - 13}
                  size={9}
                  color="var(--warning-foreground)"
                  strokeWidth={2.4}
                />
              ) : null}
              <text
                x={gap.x + gap.width / 2 + (gap.pastTtl ? 4 : 0)}
                y={TOP - 10}
                textAnchor="middle"
                {...TICK}
                fill={gap.pastTtl ? 'var(--warning-foreground)' : TICK.fill}
              >
                {gap.label}
              </text>
            </g>
          ) : null}
        </g>
      ))}

      {/* Turn axis. */}
      {shown.map((turn, index) =>
        index % Math.max(1, Math.ceil(28 / unit)) === 0 ? (
          <text key={`t-${turn.turn}`} x={xs[index]} y={g.height - 6} textAnchor="middle" {...TICK}>
            {turn.turn}
          </text>
        ) : null,
      )}
      <text x={LEFT - 10} y={g.height - 6} textAnchor="end" {...TICK}>
        Turn
      </text>

      {g.tracks.map((track) => (
        <g key={track.id}>
          <line
            x1={LEFT}
            x2={right}
            y1={track.y + track.height + GAP / 2}
            y2={track.y + track.height + GAP / 2}
            stroke="var(--border)"
            strokeDasharray="2 4"
          />
          <Glyph
            icon={track.icon}
            x={14}
            y={track.y + 8}
            size={12}
            color="var(--subtle-foreground)"
          />
          <text
            x={LEFT - 10}
            y={track.y + 12}
            textAnchor="end"
            {...LABEL}
            fontWeight={550}
            fill="var(--foreground)"
          >
            {track.label}
          </text>
        </g>
      ))}
      {columnLabels}

      <g clipPath={`url(#${clipId})`}>
        {g.tracks.map((track, order) => (
          <g key={`${track.id}-data`} {...enter(order)}>
            {tracks[track.id]}
          </g>
        ))}
      </g>
    </>
  )
})

export default function RoutingMemoryTimeline({
  view,
  modelColors,
  selected,
  onSelect,
  onTogglePlay,
  toolbar,
}: {
  view: SessionView
  modelColors: Map<string, string>
  selected: number | null
  onSelect: (index: number) => void
  /** Space in the timeline plays or pauses the session. */
  onTogglePlay?: () => void
  /** Controls drawn above the chart, such as playback. */
  toolbar?: ReactNode
}) {
  const [wrapRef, width] = useElementWidth<HTMLDivElement>()
  const svgRef = useRef<SVGSVGElement>(null)
  const ids = useId().replace(/[^a-zA-Z0-9]/g, '')
  const reduced = useReducedMotion() ?? false
  const providers = useModelProviders()
  const { turns } = view
  const [window, setWindow] = useState<TurnWindow>(() => initialWindow(turns.length, selected))
  const [hover, setHover] = useState<{ index: number; x: number; y: number } | null>(null)

  // When a refresh brings more turns, a window that showed the session's end follows it there.
  const counted = useRef(turns.length)
  useEffect(() => {
    const before = counted.current
    if (before === turns.length) return
    counted.current = turns.length
    setWindow((current) =>
      current.end >= before
        ? initialWindow(turns.length, null)
        : clampWindow(current.start, current.end - current.start, turns.length),
    )
  }, [turns.length])

  useEffect(() => {
    if (selected !== null) setWindow((current) => windowShowing(current, selected, turns.length))
  }, [selected, turns.length])

  // The chart follows the window at low priority, so the mini-map's brush keeps up with the pointer.
  const drawn = useDeferredValue(window)
  const g = useGeometry(view, drawn, width)
  const local = (index: number | null) =>
    index !== null && index >= drawn.start && index < drawn.end ? index - drawn.start : null
  const selectedLocal = local(selected)

  const move = (index: number) => {
    const next = Math.max(0, Math.min(turns.length - 1, index))
    onSelect(next)
    const shown = local(next)
    setHover(shown === null ? null : { index: next, x: g.xs[shown], y: TOP })
  }
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const current = selected ?? hover?.index ?? -1
    if (event.key === 'ArrowRight') move(current + 1)
    else if (event.key === 'ArrowLeft') move(current < 0 ? turns.length - 1 : current - 1)
    else if (event.key === 'Home') move(0)
    else if (event.key === 'End') move(turns.length - 1)
    else if (event.key === ' ' && onTogglePlay) onTogglePlay()
    else return
    event.preventDefault()
  }

  const pointerIndex = (clientX: number, svg: SVGSVGElement) => {
    const box = svg.getBoundingClientRect()
    return drawn.start + nearestIndex(g.xs, clientX - box.left)
  }

  const tipTurn = hover ? turns[hover.index] : null
  const hoverLocal = local(hover?.index ?? null)
  const legend = useMemo(() => {
    const rulesShown = [
      ...new Set(turns.flatMap((turn) => (turn.rule_fired ? [turn.rule_fired] : []))),
    ]
    const sources = new Map(turns.map((turn) => [sourceInfo(turn).label, sourceInfo(turn)]))
    return (
      <>
        {g.actions.length ? (
          <LegendGroup title="Decision">
            {g.actions.map((action) => (
              <LegendSwatch
                key={action}
                color={actionColor(action)}
                icon={actionIcon(action)}
                label={actionLabel(action)}
              />
            ))}
            {rulesShown.map((rule) => {
              const info = ruleInfo(rule)
              return (
                <LegendSwatch key={rule} icon={info.icon} label={info.label} title={info.detail} />
              )
            })}
          </LegendGroup>
        ) : null}
        <LegendGroup title="Answers">
          <LegendSwatch color={FEEDBACK_COLORS.positive} label="Positive" />
          <LegendSwatch color={FEEDBACK_COLORS['negative-explicit']} label="Negative" />
          <LegendSwatch color={FEEDBACK_COLORS['negative-implicit']} label="Implicit" />
          {[...sources.values()]
            .filter((info) => info.tone !== 'model')
            .map((info) => (
              <LegendSwatch
                key={info.label}
                icon={info.icon}
                label={info.label}
                title={info.detail}
              />
            ))}
        </LegendGroup>
        <LegendGroup title="Cost">
          {COST_PARTS.map((part) => (
            <LegendSwatch key={part.key} color={part.color} label={part.label} />
          ))}
        </LegendGroup>
        <LegendGroup title="Models">
          {[...modelColors.entries()].map(([name, color]) => (
            <LegendSwatch key={name} color={color} label={<ModelLabel model={name} size={12} />} />
          ))}
        </LegendGroup>
      </>
    )
  }, [turns, g.actions, modelColors])

  const xSelected = selectedLocal !== null ? g.xs[selectedLocal] - g.unit / 2 : 0

  return (
    <ChartFrame
      title="Turn timeline"
      icon={Layers}
      description="Every track shares the turn axis; idle gaps take space, and a gap past the cache TTL is marked."
      scope={view.summary.session_ref}
      svgRef={svgRef}
      legend={legend}
    >
      {toolbar}
      <div
        ref={wrapRef}
        className="relative w-full rounded-md outline-none focus-visible:ring-2 focus-visible:ring-ring"
        tabIndex={0}
        role="group"
        aria-label="Turn timeline. Left and right arrow keys move between turns; the selected turn opens below. Space plays or pauses."
        onKeyDown={onKeyDown}
        onMouseLeave={() => setHover(null)}
      >
        <svg
          ref={svgRef}
          width={width}
          height={g.height}
          viewBox={`0 0 ${width} ${g.height}`}
          role="img"
          aria-label={
            turns.length > g.shown.length
              ? `Routing memory of ${turns.length} turns, turns ${drawn.start + 1} to ${drawn.end} shown`
              : `Routing memory of ${turns.length} turns`
          }
          className="block"
        >
          <TimelineLayers
            geometry={g}
            modelColors={modelColors}
            providers={providers}
            reduced={reduced}
            clipId={`rm-clip-${ids}`}
            gradientId={`rm-prefix-${ids}`}
          />

          {/* The pointer target: never exported. */}
          <g data-export="skip">
            <rect
              x={LEFT - 6}
              y={TOP - 6}
              width={Math.max(width - LEFT - RIGHT + 12, 0)}
              height={g.height - TOP}
              fill="transparent"
              style={{ cursor: 'pointer' }}
              onMouseMove={(event) => {
                const svg = event.currentTarget.ownerSVGElement as SVGSVGElement
                const box = svg.getBoundingClientRect()
                setHover({
                  index: pointerIndex(event.clientX, svg),
                  x: event.clientX - box.left,
                  y: event.clientY - box.top,
                })
              }}
              onClick={(event) =>
                onSelect(
                  pointerIndex(event.clientX, event.currentTarget.ownerSVGElement as SVGSVGElement),
                )
              }
            />
          </g>
        </svg>
        {/* Highlights move on their own layers, so the chart under them is never repainted. */}
        {hoverLocal !== null ? (
          <div
            aria-hidden="true"
            className="pointer-events-none absolute left-0 rounded-[3px] bg-foreground/[0.05] will-change-transform"
            style={{
              top: TOP - 4,
              width: g.unit,
              height: g.height - TOP - 14,
              transform: `translateX(${g.xs[hoverLocal] - g.unit / 2}px)`,
            }}
          />
        ) : null}
        {selectedLocal !== null ? (
          <div
            aria-hidden="true"
            className="pointer-events-none absolute left-0 rounded-[5px] border-[1.5px] border-primary bg-primary/[0.07] shadow-[0_0_0_4px_var(--glow-brand)] will-change-transform"
            style={{
              top: TOP - 4,
              width: g.unit,
              height: g.height - TOP - 14,
              transform: `translateX(${xSelected}px)`,
              transition: reduced ? undefined : 'transform 280ms cubic-bezier(0.16, 1, 0.3, 1)',
            }}
          />
        ) : null}
        {hover && tipTurn ? (
          <HoverTip x={hover.x} y={hover.y} width={width}>
            <TurnTip
              turn={tipTurn}
              segmentLabel={g.segmentNames.get(tipTurn.segment_id) ?? `S${tipTurn.segment_id}`}
            />
          </HoverTip>
        ) : null}
        <p className="sr-only" aria-live="polite">
          {selected !== null
            ? `Turn ${turns[selected].turn}: ${actionLabel(turns[selected].chosen)}, ${stepLabel(turns[selected].step)}, ${formatUsd(turns[selected].cost.total)}.`
            : ''}
        </p>
      </div>
      {turns.length > WINDOW_TURNS ? (
        <RoutingMemoryMinimap
          turns={turns}
          modelColors={modelColors}
          segmentColors={g.segmentColors}
          window={window}
          onWindow={setWindow}
          selected={selected}
          left={LEFT}
          right={RIGHT}
          width={width}
        />
      ) : null}
    </ChartFrame>
  )
}
