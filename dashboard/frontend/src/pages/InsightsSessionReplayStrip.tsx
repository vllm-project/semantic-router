import { useMemo, type KeyboardEvent, type MouseEvent } from 'react'

import { cn } from '../ui'

import type { ReplayRequest } from './insightsSessionReplayModel'
import {
  STRIP_WINDOW,
  modelPalette,
  segmentColor,
  stripLanes,
  stripWindowStart,
  type SegmentMark,
} from './insightsSessionReplayVisuals'
import { useElementWidth } from './useElementWidth'

const LANE_HEIGHT = 24
const LABEL_WIDTH = 92
const BAND_HEIGHT = 14

const KIND_TEXT = { instruction: 'instruction', tool: 'tool turn', side: 'side call' } as const

function markText(request: ReplayRequest, total: number): string {
  const { call } = request
  const time = new Date(request.at).toLocaleTimeString()
  const status =
    call.lifecycle_state === 'completed'
      ? String(call.response_status ?? 200)
      : call.lifecycle_state.replace('_', ' ')
  return [
    `Request ${request.index + 1} of ${total}`,
    time,
    KIND_TEXT[request.kind],
    call.agent === 'main' ? 'main agent' : call.agent,
    call.decision,
    call.model,
    status,
  ]
    .filter(Boolean)
    .join(' · ')
}

/**
 * The session's requests as marks on its agents' lanes: tall for an
 * instruction, short for a tool turn, a dot for a side call, coloured by the
 * model that answered, with a cap where it failed or fell back. The playhead
 * marks the request in the replay; a click or the arrow keys move it.
 */
export default function InsightsSessionReplayStrip({
  requests,
  segments,
  current,
  onSeek,
}: {
  requests: ReplayRequest[]
  /** The routing memory's task segment of each request, from segmentTrack. */
  segments: SegmentMark[]
  current: number
  onSeek: (index: number) => void
}) {
  const [ref, width] = useElementWidth<HTMLDivElement>(960)
  const colors = useMemo(() => modelPalette(requests), [requests])
  const { labels, laneOf } = useMemo(() => stripLanes(requests), [requests])
  const total = requests.length
  const from = stripWindowStart(current, total)
  const shown = requests.slice(from, from + STRIP_WINDOW)
  const track = Math.max(120, width - LABEL_WIDTH)
  const slot = track / Math.max(shown.length, 24)
  const bar = Math.max(1.5, Math.min(14, slot - (slot > 4 ? 2 : 0.5)))
  const lanesHeight = labels.length * LANE_HEIGHT + 4
  const height = lanesHeight + BAND_HEIGHT + 4
  const request = requests[current]
  // Consecutive requests in one segment draw as one block of the memory band.
  const blocks: { from: number; to: number; segment: number; returned: boolean }[] = []
  shown.forEach((_, offset) => {
    const mark = segments[from + offset]
    if (mark?.segment === undefined) return
    const last = blocks[blocks.length - 1]
    if (
      last &&
      last.segment === mark.segment &&
      last.to === offset - 1 &&
      mark.move !== 'returned'
    ) {
      last.to = offset
    } else {
      blocks.push({
        from: offset,
        to: offset,
        segment: mark.segment,
        returned: mark.move === 'returned',
      })
    }
  })

  const onClick = (event: MouseEvent<HTMLDivElement>) => {
    const left = event.currentTarget.getBoundingClientRect().left + LABEL_WIDTH
    const offset = Math.floor((event.clientX - left) / slot)
    if (offset >= 0 && offset < shown.length) onSeek(from + offset)
  }

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const moves: Record<string, number> = {
      ArrowLeft: -1,
      ArrowRight: 1,
      PageUp: -10,
      PageDown: 10,
    }
    if (event.key in moves) onSeek(Math.max(0, Math.min(total - 1, current + moves[event.key])))
    else if (event.key === 'Home') onSeek(0)
    else if (event.key === 'End') onSeek(total - 1)
    else return
    event.preventDefault()
    event.stopPropagation()
  }

  return (
    <div className="flex flex-col gap-1.5">
      <div
        ref={ref}
        role="slider"
        tabIndex={0}
        aria-label="Request in the replay"
        aria-valuemin={1}
        aria-valuemax={Math.max(1, total)}
        aria-valuenow={current + 1}
        aria-valuetext={request ? markText(request, total) : undefined}
        onKeyDown={onKeyDown}
        onClick={onClick}
        className="relative cursor-pointer rounded-lg focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/40"
      >
        <div
          className="absolute left-0 top-0 flex flex-col"
          style={{ width: LABEL_WIDTH }}
          aria-hidden="true"
        >
          {labels.map((label) => (
            <span
              key={label}
              className="truncate pr-2 text-[11px] leading-6 text-subtle-foreground"
              style={{ height: LANE_HEIGHT }}
            >
              {label}
            </span>
          ))}
          <span
            className="truncate pr-2 text-[11px] text-subtle-foreground"
            style={{ marginTop: 4, height: BAND_HEIGHT, lineHeight: `${BAND_HEIGHT}px` }}
          >
            Memory
          </span>
        </div>
        <svg
          width={track}
          height={height}
          className="block"
          style={{ marginLeft: LABEL_WIDTH }}
          aria-hidden="true"
        >
          {labels.map((label, lane) => (
            <line
              key={label}
              x1={0}
              x2={track}
              y1={(lane + 1) * LANE_HEIGHT - 2.5}
              y2={(lane + 1) * LANE_HEIGHT - 2.5}
              stroke="var(--border)"
            />
          ))}
          {shown.map((one, offset) => {
            const index = from + offset
            const lane = laneOf.get(one.call.agent || 'main') ?? 0
            const markHeight = one.kind === 'instruction' ? 18 : one.kind === 'tool' ? 10 : 5
            const x = offset * slot + (slot - bar) / 2
            const y = (lane + 1) * LANE_HEIGHT - 3 - markHeight
            const failed =
              one.call.lifecycle_state === 'failed' || one.call.lifecycle_state === 'aborted'
            const fellBack = one.call.markers?.includes('fallback')
            const color = one.call.model
              ? (colors.get(one.call.model) ?? 'var(--chart-8)')
              : 'var(--chart-8)'
            return (
              <g key={one.recordId} data-request={index} opacity={index <= current ? 1 : 0.42}>
                <title>{markText(one, total)}</title>
                <rect x={offset * slot} y={0} width={slot} height={height} fill="transparent" />
                <rect
                  x={x}
                  y={y}
                  width={bar}
                  height={markHeight}
                  rx={Math.min(2, bar / 2)}
                  fill={color}
                />
                {failed || fellBack ? (
                  <rect
                    x={x}
                    y={y - 3}
                    width={bar}
                    height={2}
                    rx={1}
                    fill={failed ? 'var(--destructive)' : 'var(--warning)'}
                  />
                ) : null}
              </g>
            )
          })}
          <g data-memory-band>
            {blocks.map((block) => {
              const x = block.from * slot + 1
              const width = (block.to - block.from + 1) * slot - 2
              return (
                <g key={`${block.from}-${block.segment}`} data-segment={block.segment}>
                  <title>{`Task segment ${block.segment}${block.returned ? ', returned to' : ''}`}</title>
                  <rect
                    x={x}
                    y={lanesHeight + 2}
                    width={Math.max(2, width)}
                    height={BAND_HEIGHT - 2}
                    rx={3}
                    fill={segmentColor(block.segment)}
                    fillOpacity={0.28}
                    stroke={segmentColor(block.segment)}
                    strokeOpacity={0.7}
                  />
                  {width > 26 ? (
                    <text
                      x={x + 5}
                      y={lanesHeight + BAND_HEIGHT - 2.5}
                      fontSize={9.5}
                      fontWeight={600}
                      className="fill-foreground"
                    >
                      {block.returned ? '↩ ' : ''}S{block.segment}
                    </text>
                  ) : null}
                </g>
              )
            })}
          </g>
          {request && current >= from && current < from + STRIP_WINDOW ? (
            <g pointerEvents="none">
              <rect
                x={(current - from) * slot}
                y={0}
                width={slot}
                height={height}
                fill="var(--primary)"
                fillOpacity={0.1}
                rx={2}
              />
              <line
                x1={(current - from + 0.5) * slot}
                x2={(current - from + 0.5) * slot}
                y1={0}
                y2={height}
                stroke="var(--primary)"
                strokeWidth={1.5}
              />
            </g>
          ) : null}
        </svg>
      </div>
      <div className="flex items-center justify-between gap-3 pl-[92px] font-mono text-[10.5px] tabular-nums text-subtle-foreground">
        <span>
          {shown[0] ? new Date(shown[0].at).toLocaleTimeString() : ''}
          {from > 0 ? ` · from request ${from + 1}` : ''}
        </span>
        <span className={cn(total > STRIP_WINDOW ? 'inline' : 'hidden')}>
          requests {from + 1}–{Math.min(total, from + STRIP_WINDOW)} of {total}
        </span>
        <span>{shown.length ? new Date(shown[shown.length - 1].at).toLocaleTimeString() : ''}</span>
      </div>
    </div>
  )
}
