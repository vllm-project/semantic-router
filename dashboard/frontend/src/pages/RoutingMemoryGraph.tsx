import { useMemo, useRef, useState } from 'react'
import { motion, useReducedMotion } from 'framer-motion'
import { GitBranch, Workflow } from 'lucide-react'

import type { SessionView } from './routingMemoryTypes'
import {
  dominantStep,
  linear,
  sankeyLayout,
  segmentEdges,
  stepKey,
  stepLabel,
} from './routingMemoryLayout'
import { ModelLabel, ModelMark } from '../components/marks/BrandMarks.tsx'
import { ChartEmpty, ChartFrame, HoverTip, LegendSwatch, TipRow } from './RoutingMemoryChart'
import { EASE_OUT } from '../components/marks/MotionNumber'
import { useElementWidth } from './useElementWidth'

type Tip = { x: number; y: number; rows: [string, string][]; title: string }

function pointer(event: React.MouseEvent<SVGElement>) {
  const box = (event.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect()
  return { x: event.clientX - box.left, y: event.clientY - box.top }
}

export function SegmentGraph({
  view,
  modelColors,
}: {
  view: SessionView
  modelColors: Map<string, string>
}) {
  const [wrapRef, width] = useElementWidth<HTMLDivElement>()
  const svgRef = useRef<SVGSVGElement>(null)
  const reduced = useReducedMotion() ?? false
  const [tip, setTip] = useState<Tip | null>(null)
  const height = 300
  const mid = 150
  const { turns, segments } = view
  const edges = useMemo(() => segmentEdges(turns), [turns])
  const maxTurns = Math.max(...segments.map((segment) => segment.turns), 1)
  const radius = (n: number) => 11 + 20 * Math.sqrt(n / maxTurns)
  // Segments in the order they opened, evenly spaced: a segment that spans a
  // return would otherwise sit on top of the ones it outlived.
  const ordered = [...segments].sort((a, b) => a.opened_turn - b.opened_turn)
  const x = linear([0, Math.max(ordered.length - 1, 1)], [64, width - 64])
  const position = new Map(
    ordered.map((segment, index) => [segment.id, ordered.length === 1 ? width / 2 : x(index)]),
  )
  const order = new Map(ordered.map((segment, index) => [segment.id, index]))

  const maxCount = Math.max(...edges.map((edge) => edge.count), 1)

  return (
    <ChartFrame
      title="Task segments"
      icon={GitBranch}
      tone="teal"
      description="A node per task segment, sized by turns and coloured by the model that served most of it; arcs above are moves forward, dashed arcs below are returns."
      scope={view.summary.session_ref}
      svgRef={svgRef}
      legend={[...modelColors.entries()].map(([name, color]) => (
        <LegendSwatch key={name} color={color} label={<ModelLabel model={name} size={12} />} />
      ))}
    >
      <div ref={wrapRef} className="relative">
        <svg
          ref={svgRef}
          onMouseLeave={() => setTip(null)}
          width={width}
          height={height}
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`${segments.length} task segments and ${edges.length} moves between them`}
        >
          <defs>
            <marker
              id="rm-arrow"
              viewBox="0 0 10 10"
              refX="9"
              refY="5"
              markerWidth="7"
              markerHeight="7"
              orient="auto-start-reverse"
            >
              <path d="M0,0L10,5L0,10z" fill="var(--muted-foreground)" />
            </marker>
          </defs>
          {edges.map((edge, index) => {
            const x1 = position.get(edge.from) ?? 0
            const x2 = position.get(edge.to) ?? 0
            const backward = edge.returns || x2 < x1
            const lift = Math.min(120, 30 + Math.abs(x2 - x1) * 0.35)
            const cy = backward ? mid + lift : mid - lift
            return (
              <motion.path
                key={`${edge.from}-${edge.to}`}
                d={`M${x1},${mid}Q${(x1 + x2) / 2},${cy} ${x2},${mid}`}
                fill="none"
                stroke="var(--muted-foreground)"
                strokeOpacity={0.75}
                strokeWidth={1 + (3 * edge.count) / maxCount}
                strokeDasharray={backward ? '5 4' : undefined}
                markerEnd="url(#rm-arrow)"
                {...(reduced || backward
                  ? { initial: false }
                  : {
                      initial: { pathLength: 0 },
                      animate: { pathLength: 1 },
                      transition: { delay: 0.25 + index * 0.08, duration: 0.7, ease: EASE_OUT },
                    })}
                onMouseMove={(event) =>
                  setTip({
                    ...pointer(event),
                    title: `S${edge.from} → S${edge.to}`,
                    rows: [
                      ['Moves', String(edge.count)],
                      ['Kind', edge.returns ? 'return' : 'continuity'],
                    ],
                  })
                }
              />
            )
          })}
          {segments.map((segment) => {
            const cx = position.get(segment.id) ?? 0
            const step = dominantStep(turns, segment.id)
            const r = radius(segment.turns)
            return (
              <motion.g
                key={segment.id}
                {...(reduced
                  ? { initial: false }
                  : {
                      initial: { opacity: 0, scale: 0.6 },
                      animate: { opacity: 1, scale: 1 },
                      transition: {
                        delay: (order.get(segment.id) ?? 0) * 0.08,
                        duration: 0.5,
                        ease: EASE_OUT,
                      },
                    })}
                onMouseMove={(event) =>
                  setTip({
                    ...pointer(event),
                    title: `S${segment.id} · ${segment.type || 'unknown'}`,
                    rows: [
                      ['Opened by', segment.role0 || 'unknown'],
                      ['Turns', `${segment.turns} (${segment.opened_turn}–${segment.last_turn})`],
                      ['Status', segment.status],
                      ['Models', segment.model_steps.map(stepLabel).join(', ')],
                      [
                        'Returns from',
                        segment.returns_from.length
                          ? segment.returns_from.map((id) => `S${id}`).join(', ')
                          : '—',
                      ],
                      ['Opener resolved', segment.opener_resolved_last ? 'yes' : 'labels only'],
                    ],
                  })
                }
              >
                <circle
                  cx={cx}
                  cy={mid}
                  r={r + 5}
                  fill={step ? (modelColors.get(step.model) ?? 'var(--muted)') : 'var(--muted)'}
                  fillOpacity={0.16}
                />
                <circle
                  cx={cx}
                  cy={mid}
                  r={r}
                  fill={step ? (modelColors.get(step.model) ?? 'var(--muted)') : 'var(--muted)'}
                  stroke="var(--card)"
                  strokeWidth={2}
                />
                <text
                  x={cx}
                  y={mid + 4}
                  textAnchor="middle"
                  fontSize={11}
                  fontWeight={650}
                  fill="#ffffff"
                >
                  S{segment.id}
                </text>
                {step ? (
                  <g>
                    <circle
                      cx={cx + r * 0.72}
                      cy={mid - r * 0.72}
                      r={9}
                      fill="var(--card)"
                      stroke="var(--border-strong)"
                    />
                    <ModelMark
                      model={step.model}
                      size={12}
                      x={cx + r * 0.72 - 6}
                      y={mid - r * 0.72 - 6}
                    />
                  </g>
                ) : null}
                <text
                  x={cx}
                  y={mid + r + 17}
                  textAnchor="middle"
                  fontSize={11}
                  fontWeight={500}
                  fill="var(--foreground)"
                >
                  {segment.type || 'unknown'}
                </text>
                <text
                  x={cx}
                  y={mid + r + 30}
                  textAnchor="middle"
                  fontSize={10}
                  fill="var(--subtle-foreground)"
                >
                  {segment.turns} turns
                </text>
              </motion.g>
            )
          })}
        </svg>
        {tip ? (
          <HoverTip x={tip.x} y={tip.y} width={width}>
            <div className="mb-1 font-medium text-foreground">{tip.title}</div>
            {tip.rows.map(([label, value]) => (
              <TipRow key={label} label={label} value={value} />
            ))}
          </HoverTip>
        ) : null}
      </div>
    </ChartFrame>
  )
}

export function TransitionSankey({
  view,
  modelColors,
}: {
  view: SessionView
  modelColors: Map<string, string>
}) {
  const [wrapRef, width] = useElementWidth<HTMLDivElement>()
  const svgRef = useRef<SVGSVGElement>(null)
  const reduced = useReducedMotion() ?? false
  const [tip, setTip] = useState<Tip | null>(null)
  const height = 300
  const inner = height - 32
  const nodeWidth = 14
  const layout = useMemo(() => sankeyLayout(view.transitions, inner), [view.transitions, inner])
  const total = view.transitions.reduce((sum, link) => sum + link.count, 0)
  // Room for a mark and a label such as "Claude-Sonnet-5-5 · high · 12" on each side.
  const labelRoom = Math.min(240, width * 0.36)
  const x0 = labelRoom
  const x1 = width - labelRoom - nodeWidth
  const color = (model: string) => modelColors.get(model) ?? 'var(--muted-foreground)'
  const a = x0 + nodeWidth
  const mx = (a + x1) / 2

  return (
    <ChartFrame
      title="Model transitions"
      icon={Workflow}
      tone="violet"
      description="From each turn's step to the next turn's; a band's width is the number of moves, and a step to itself is a kept turn."
      scope={view.summary.session_ref}
      svgRef={svgRef}
    >
      <div ref={wrapRef} className="relative">
        <svg
          ref={svgRef}
          onMouseLeave={() => setTip(null)}
          width={width}
          height={height}
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={`${total} moves between model steps`}
        >
          {total === 0 ? (
            <ChartEmpty
              width={width}
              height={height}
              title="No moves between steps yet"
              detail={
                view.turns.length <= 1
                  ? 'A move needs two turns; this session has one'
                  : 'Every turn so far was recorded without a next step'
              }
            />
          ) : (
            <>
              <g transform="translate(0,16)">
                {layout.links.map((link, index) => {
                  const kept = stepKey(link.from.step) === stepKey(link.to.step)
                  const d = `M${a},${link.y0}C${mx},${link.y0} ${mx},${link.y1} ${x1},${link.y1}L${x1},${link.y1 + link.width}C${mx},${link.y1 + link.width} ${mx},${link.y0 + link.width} ${a},${link.y0 + link.width}Z`
                  const c0 = link.y0 + link.width / 2
                  const c1 = link.y1 + link.width / 2
                  return (
                    <g key={`${link.from.key}>${link.to.key}`}>
                      <motion.path
                        d={d}
                        fill={color(link.from.step.model)}
                        fillOpacity={kept ? 0.22 : 0.42}
                        {...(reduced
                          ? { initial: false }
                          : {
                              initial: { opacity: 0 },
                              animate: { opacity: 1 },
                              transition: {
                                delay: 0.2 + index * 0.05,
                                duration: 0.6,
                                ease: EASE_OUT,
                              },
                            })}
                        onMouseMove={(event) => {
                          const p = pointer(event)
                          setTip({
                            x: p.x,
                            y: p.y,
                            title: `${stepLabel(link.from.step)} → ${stepLabel(link.to.step)}`,
                            rows: [
                              ['Moves', String(link.count)],
                              ['Share', `${((link.count / (total || 1)) * 100).toFixed(1)}%`],
                            ],
                          })
                        }}
                      />
                      {reduced ? null : (
                        <path
                          data-export="skip"
                          aria-hidden="true"
                          d={`M${a},${c0}C${mx},${c0} ${mx},${c1} ${x1},${c1}`}
                          fill="none"
                          stroke={color(link.from.step.model)}
                          strokeOpacity={kept ? 0.5 : 0.95}
                          strokeWidth={Math.max(Math.min(link.width * 0.3, 3.5), 1)}
                          strokeLinecap="round"
                          strokeDasharray="2 14"
                          className="pointer-events-none animate-flow-dash"
                          style={{
                            animationDuration: `${Math.max(0.7, 2.2 - link.count * 0.15)}s`,
                          }}
                        />
                      )}
                    </g>
                  )
                })}
                {[...layout.left, ...layout.right].map((node, index) => {
                  const nx = node.side === 'from' ? x0 : x1
                  const labelY = node.y + node.height / 2
                  const markX = node.side === 'from' ? nx - 22 : nx + nodeWidth + 8
                  return (
                    <motion.g
                      key={`${node.side}-${node.key}`}
                      {...(reduced
                        ? { initial: false }
                        : {
                            initial: { opacity: 0, x: node.side === 'from' ? -8 : 8 },
                            animate: { opacity: 1, x: 0 },
                            transition: { delay: index * 0.04, duration: 0.5, ease: EASE_OUT },
                          })}
                    >
                      <rect
                        x={nx}
                        y={node.y}
                        width={nodeWidth}
                        height={Math.max(node.height, 1)}
                        rx={3}
                        fill={color(node.step.model)}
                      />
                      <ModelMark model={node.step.model} size={14} x={markX} y={labelY - 7} />
                      <text
                        x={node.side === 'from' ? markX - 6 : markX + 20}
                        y={labelY + 4}
                        textAnchor={node.side === 'from' ? 'end' : 'start'}
                        fontSize={11}
                        fill="var(--foreground)"
                      >
                        {stepLabel(node.step)} · {node.value}
                      </text>
                    </motion.g>
                  )
                })}
              </g>
              <text
                x={x0 + nodeWidth / 2}
                y={11}
                textAnchor="middle"
                fontSize={10}
                fill="var(--subtle-foreground)"
              >
                from
              </text>
              <text
                x={x1 + nodeWidth / 2}
                y={11}
                textAnchor="middle"
                fontSize={10}
                fill="var(--subtle-foreground)"
              >
                to
              </text>
            </>
          )}
        </svg>
        {tip ? (
          <HoverTip x={tip.x} y={tip.y} width={width}>
            <div className="mb-1 font-medium text-foreground">{tip.title}</div>
            {tip.rows.map(([label, value]) => (
              <TipRow key={label} label={label} value={value} />
            ))}
          </HoverTip>
        ) : null}
      </div>
    </ChartFrame>
  )
}
