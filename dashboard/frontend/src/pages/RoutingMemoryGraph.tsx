import { useMemo, useRef, useState } from 'react'

import type { SessionView } from './routingMemoryTypes'
import {
  dominantStep,
  linear,
  sankeyLayout,
  segmentEdges,
  stepKey,
  stepLabel,
} from './routingMemoryLayout'
import { ChartEmpty, ChartFrame, HoverTip, LegendSwatch, TipRow } from './RoutingMemoryChart'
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
  const [tip, setTip] = useState<Tip | null>(null)
  const height = 300
  const mid = 150
  const { turns, segments } = view
  const edges = useMemo(() => segmentEdges(turns), [turns])
  const maxTurns = Math.max(...segments.map((segment) => segment.turns), 1)
  const radius = (n: number) => 9 + 20 * Math.sqrt(n / maxTurns)
  // Segments in the order they opened, evenly spaced: a segment that spans a
  // return would otherwise sit on top of the ones it outlived.
  const ordered = [...segments].sort((a, b) => a.opened_turn - b.opened_turn)
  const x = linear([0, Math.max(ordered.length - 1, 1)], [64, width - 64])
  const position = new Map(
    ordered.map((segment, index) => [segment.id, ordered.length === 1 ? width / 2 : x(index)]),
  )

  const maxCount = Math.max(...edges.map((edge) => edge.count), 1)

  return (
    <ChartFrame
      title="Task segments"
      description="A node per task segment, sized by turns and coloured by the model that served most of it; arcs above are moves forward, dashed arcs below are returns."
      scope={view.summary.session_ref}
      svgRef={svgRef}
      legend={[...modelColors.entries()].map(([name, color]) => (
        <LegendSwatch key={name} color={color} label={name} />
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
          {edges.map((edge) => {
            const x1 = position.get(edge.from) ?? 0
            const x2 = position.get(edge.to) ?? 0
            const backward = edge.returns || x2 < x1
            const lift = Math.min(120, 30 + Math.abs(x2 - x1) * 0.35)
            const cy = backward ? mid + lift : mid - lift
            return (
              <path
                key={`${edge.from}-${edge.to}`}
                d={`M${x1},${mid}Q${(x1 + x2) / 2},${cy} ${x2},${mid}`}
                fill="none"
                stroke="var(--muted-foreground)"
                strokeOpacity={0.75}
                strokeWidth={1 + (3 * edge.count) / maxCount}
                strokeDasharray={backward ? '5 4' : undefined}
                markerEnd="url(#rm-arrow)"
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
              <g
                key={segment.id}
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
                  r={r}
                  fill={step ? (modelColors.get(step.model) ?? 'var(--muted)') : 'var(--muted)'}
                  fillOpacity={1}
                  stroke="var(--card)"
                  strokeWidth={2}
                />
                <text
                  x={cx}
                  y={mid + 4}
                  textAnchor="middle"
                  fontSize={11}
                  fontWeight={600}
                  fill="#ffffff"
                >
                  S{segment.id}
                </text>
                <text
                  x={cx}
                  y={mid + r + 16}
                  textAnchor="middle"
                  fontSize={11}
                  fill="var(--foreground)"
                >
                  {segment.type || 'unknown'}
                </text>
                <text
                  x={cx}
                  y={mid + r + 29}
                  textAnchor="middle"
                  fontSize={10}
                  fill="var(--subtle-foreground)"
                >
                  {segment.turns} turns
                </text>
              </g>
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
  const [tip, setTip] = useState<Tip | null>(null)
  const height = 300
  const inner = height - 32
  const nodeWidth = 14
  const layout = useMemo(() => sankeyLayout(view.transitions, inner), [view.transitions, inner])
  const total = view.transitions.reduce((sum, link) => sum + link.count, 0)
  const labelRoom = Math.min(190, width * 0.24)
  const x0 = labelRoom
  const x1 = width - labelRoom - nodeWidth
  const color = (model: string) => modelColors.get(model) ?? 'var(--muted-foreground)'

  return (
    <ChartFrame
      title="Model transitions"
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
                {layout.links.map((link) => {
                  const mx = (x0 + nodeWidth + x1) / 2
                  const a = x0 + nodeWidth
                  const d = `M${a},${link.y0}C${mx},${link.y0} ${mx},${link.y1} ${x1},${link.y1}L${x1},${link.y1 + link.width}C${mx},${link.y1 + link.width} ${mx},${link.y0 + link.width} ${a},${link.y0 + link.width}Z`
                  return (
                    <path
                      key={`${link.from.key}>${link.to.key}`}
                      d={d}
                      fill={color(link.from.step.model)}
                      fillOpacity={stepKey(link.from.step) === stepKey(link.to.step) ? 0.22 : 0.42}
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
                  )
                })}
                {[...layout.left, ...layout.right].map((node) => {
                  const nx = node.side === 'from' ? x0 : x1
                  return (
                    <g key={`${node.side}-${node.key}`}>
                      <rect
                        x={nx}
                        y={node.y}
                        width={nodeWidth}
                        height={Math.max(node.height, 1)}
                        rx={2}
                        fill={color(node.step.model)}
                      />
                      <text
                        x={node.side === 'from' ? nx - 8 : nx + nodeWidth + 8}
                        y={node.y + node.height / 2 + 4}
                        textAnchor={node.side === 'from' ? 'end' : 'start'}
                        fontSize={11}
                        fill="var(--foreground)"
                      >
                        {stepLabel(node.step)} · {node.value}
                      </text>
                    </g>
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
