import { memo, useRef, type KeyboardEvent, type PointerEvent } from 'react'
import { Maximize2, ZoomIn, ZoomOut } from 'lucide-react'

import { Button } from '../ui'
import type { TurnTrace } from './routingMemoryTypes'
import {
  MIN_WINDOW_TURNS,
  WINDOW_TURNS,
  clampWindow,
  runsOf,
  type TurnWindow,
} from './routingMemoryLayout'

const HEIGHT = 46

type Drag = { mode: 'move' | 'start' | 'end'; from: number; window: TurnWindow }

/**
 * Every turn of a long session at a glance (task segments, models, cost) with
 * the window the timeline draws; drag it, its edges or click to move it.
 */
export default memo(function RoutingMemoryMinimap({
  turns,
  modelColors,
  segmentColors,
  window,
  onWindow,
  selected,
  left,
  right,
  width,
}: {
  turns: TurnTrace[]
  modelColors: Map<string, string>
  segmentColors: Map<string, string>
  window: TurnWindow
  onWindow: (window: TurnWindow) => void
  selected: number | null
  left: number
  right: number
  width: number
}) {
  const drag = useRef<Drag | null>(null)
  const count = turns.length
  const plot = Math.max(width - left - right, 120)
  const step = plot / count
  const xOf = (index: number) => left + index * step
  const span = window.end - window.start
  const maxCost = Math.max(...turns.map((turn) => turn.cost.total), 1e-6)
  const costTop = 26
  const costHeight = HEIGHT - costTop - 2

  const turnAt = (event: PointerEvent<SVGElement>) => {
    const box = (
      event.currentTarget.ownerSVGElement ?? (event.currentTarget as SVGSVGElement)
    ).getBoundingClientRect()
    return (event.clientX - box.left - left) / step
  }
  const begin = (mode: Drag['mode']) => (event: PointerEvent<SVGElement>) => {
    event.stopPropagation()
    event.currentTarget.setPointerCapture(event.pointerId)
    drag.current = { mode, from: turnAt(event), window }
  }
  const onMove = (event: PointerEvent<SVGElement>) => {
    const current = drag.current
    if (!current) return
    const delta = Math.round(turnAt(event) - current.from)
    const { start, end } = current.window
    if (current.mode === 'move') onWindow(clampWindow(start + delta, end - start, count))
    else if (current.mode === 'start') {
      const from = Math.max(0, Math.min(start + delta, end - MIN_WINDOW_TURNS))
      onWindow(clampWindow(from, end - from, count))
    } else {
      const to = Math.min(count, Math.max(end + delta, start + MIN_WINDOW_TURNS))
      onWindow(clampWindow(start, to - start, count))
    }
  }
  const end = () => {
    drag.current = null
  }
  const zoom = (factor: number) =>
    onWindow(
      clampWindow(window.start + span / 2 - (span * factor) / 2, Math.round(span * factor), count),
    )

  const onKeyDown = (event: KeyboardEvent<SVGGElement>) => {
    const moves: Record<string, number> = {
      ArrowLeft: -1,
      ArrowRight: 1,
      PageUp: -span,
      PageDown: span,
      Home: -count,
      End: count,
    }
    if (event.key in moves) onWindow(clampWindow(window.start + moves[event.key], span, count))
    else if (event.key === '+' || event.key === '=') zoom(0.5)
    else if (event.key === '-') zoom(2)
    else return
    event.preventDefault()
  }

  const segmentRuns = runsOf(turns, (turn) => turn.segment_id)
  const modelRuns = runsOf(turns, (turn) => turn.step.model)
  const costPath = turns
    .map((turn, index) => {
      const h = (turn.cost.total / maxCost) * costHeight
      return `M${(xOf(index) + step * 0.15).toFixed(1)},${(costTop + costHeight).toFixed(1)}v${(-h).toFixed(1)}h${Math.max(step * 0.7, 0.6).toFixed(1)}v${h.toFixed(1)}z`
    })
    .join('')
  const x0 = xOf(window.start)
  const x1 = xOf(window.end)

  return (
    <div className="flex flex-col gap-1.5 border-t border-border pt-3">
      <div className="flex items-center justify-between gap-3 text-xs text-muted-foreground">
        <span>
          Turns {window.start + 1}–{window.end} of {count} shown
        </span>
        <span className="flex items-center gap-1">
          <Button
            type="button"
            variant="ghost"
            size="icon-xs"
            aria-label="Show fewer turns"
            title="Zoom in (+)"
            disabled={span <= MIN_WINDOW_TURNS}
            onClick={() => zoom(0.5)}
          >
            <ZoomIn aria-hidden="true" />
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="icon-xs"
            aria-label="Show more turns"
            title="Zoom out (−)"
            disabled={span >= count}
            onClick={() => zoom(2)}
          >
            <ZoomOut aria-hidden="true" />
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="icon-xs"
            aria-label={span >= count ? `Show ${WINDOW_TURNS} turns` : 'Show every turn'}
            title={span >= count ? `Show ${WINDOW_TURNS} turns` : 'Show every turn'}
            onClick={() =>
              onWindow(
                span >= count
                  ? clampWindow(count - WINDOW_TURNS, WINDOW_TURNS, count)
                  : { start: 0, end: count },
              )
            }
          >
            <Maximize2 aria-hidden="true" />
          </Button>
        </span>
      </div>
      <svg
        width={width}
        height={HEIGHT}
        viewBox={`0 0 ${width} ${HEIGHT}`}
        className="block touch-none select-none"
        onPointerMove={onMove}
        onPointerUp={end}
        onPointerCancel={end}
        aria-hidden={false}
      >
        <text
          x={left - 10}
          y={17}
          textAnchor="end"
          fontSize={11}
          fill="var(--muted-foreground)"
          fontFamily="var(--font-sans)"
        >
          Session overview
        </text>
        <rect
          x={left}
          y={0}
          width={plot}
          height={HEIGHT}
          rx={6}
          fill="var(--surface-sunken)"
          onPointerDown={(event) => {
            const at = turnAt(event)
            onWindow(clampWindow(at - span / 2, span, count))
          }}
          style={{ cursor: 'pointer' }}
        />
        <g pointerEvents="none">
          {segmentRuns.map((run) => (
            <rect
              key={`s-${run.first}`}
              x={xOf(run.first) + 0.5}
              y={4}
              width={Math.max((run.last - run.first + 1) * step - 1, 0.6)}
              height={6}
              rx={2}
              fill={segmentColors.get(String(turns[run.first].segment_id)) ?? 'var(--muted)'}
            />
          ))}
          {modelRuns.map((run) => (
            <rect
              key={`m-${run.first}`}
              x={xOf(run.first)}
              y={13}
              width={Math.max((run.last - run.first + 1) * step, 0.6)}
              height={9}
              fill={modelColors.get(turns[run.first].step.model) ?? 'var(--muted)'}
            />
          ))}
          <path d={costPath} fill="var(--muted-foreground)" fillOpacity={0.55} />
          {selected !== null ? (
            <line
              x1={xOf(selected) + step / 2}
              x2={xOf(selected) + step / 2}
              y1={1}
              y2={HEIGHT - 1}
              stroke="var(--primary)"
              strokeWidth={1.5}
            />
          ) : null}
          <rect
            x={left}
            y={0}
            width={Math.max(x0 - left, 0)}
            height={HEIGHT}
            fill="var(--card)"
            fillOpacity={0.62}
          />
          <rect
            x={x1}
            y={0}
            width={Math.max(left + plot - x1, 0)}
            height={HEIGHT}
            fill="var(--card)"
            fillOpacity={0.62}
          />
        </g>
        <g
          role="slider"
          tabIndex={0}
          aria-label="Turns shown in the timeline"
          aria-valuemin={1}
          aria-valuemax={Math.max(count - span + 1, 1)}
          aria-valuenow={window.start + 1}
          aria-valuetext={`Turns ${window.start + 1} to ${window.end} of ${count}`}
          onKeyDown={onKeyDown}
          className="outline-none [&:focus-visible>rect:first-child]:stroke-[3]"
        >
          <rect
            x={x0}
            y={0.75}
            width={Math.max(x1 - x0, 2)}
            height={HEIGHT - 1.5}
            rx={5}
            fill="var(--primary)"
            fillOpacity={0.08}
            stroke="var(--primary)"
            strokeWidth={1.5}
            style={{ cursor: 'grab' }}
            onPointerDown={begin('move')}
          />
          <rect
            x={x0 - 4}
            y={HEIGHT / 2 - 10}
            width={8}
            height={20}
            rx={3}
            fill="var(--card)"
            stroke="var(--primary)"
            strokeWidth={1.5}
            style={{ cursor: 'ew-resize' }}
            onPointerDown={begin('start')}
          />
          <rect
            x={x1 - 4}
            y={HEIGHT / 2 - 10}
            width={8}
            height={20}
            rx={3}
            fill="var(--card)"
            stroke="var(--primary)"
            strokeWidth={1.5}
            style={{ cursor: 'ew-resize' }}
            onPointerDown={begin('end')}
          />
        </g>
      </svg>
    </div>
  )
})
