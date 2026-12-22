import { useMemo, useState, type KeyboardEvent, type MouseEvent } from 'react'

import { cn } from '../ui'

import { formatLatency } from './insightsDisplayFormat'
import {
  ROLE_TEXT,
  agentName,
  placeText,
  windowLanes,
  type MemoryLane,
  type ReplayRole,
  type StripLane,
  type StripMark,
} from './insightsSessionReplayConversations'
import { ReplayModel } from './InsightsSessionReplayDetail'
import type { ReplayRequest } from './insightsSessionReplayModel'
import {
  ROLE_COLOR,
  STRIP_WINDOW,
  modelPalette,
  segmentColor,
  stripWindowStart,
  type SegmentMark,
} from './insightsSessionReplayVisuals'
import { useElementWidth } from './useElementWidth'

const LANE_HEIGHT = 32
/** Room above the first lane for its turn numbers. */
const PAD_TOP = 6
const LABEL_WIDTH = 148
const MODEL_HEIGHT = 6
const BAND_HEIGHT = 14
/** Room under a lane's baseline for its tool-loop brackets. */
const BELOW = 8
const ROLES: ReplayRole[] = ['instruction', 'tool', 'subagent', 'housekeeping']

const LANE_TITLE: Record<string, string> = {
  derived:
    'The client sent no conversation id, so the Router keyed this conversation on how it starts.',
  declared: 'The conversation id or thread the client sent.',
  agent: 'No conversation key is recorded for these requests, so they are grouped by agent.',
  hidden: 'Conversation keys are hidden for your role, so the requests are grouped by agent.',
  housekeeping:
    'Calls a harness makes for itself, such as titling the session, each in a conversation of its own.',
  more: 'The session’s further conversations share this lane.',
}

const MEMORY_TEXT: Partial<Record<MemoryLane, string>> = {
  loading: 'reading…',
  hidden: 'hidden for your role',
}

const MEMORY_NOTE: Partial<Record<MemoryLane, string>> = {
  off: 'No memory lane: the Router recorded no session policy for these requests.',
  unscored:
    'No memory lane: the session policy scored none of these requests, so they hold no task segment.',
}

function statusText(request: ReplayRequest): string {
  const { call } = request
  return call.lifecycle_state === 'completed'
    ? String(call.response_status ?? 200)
    : call.lifecycle_state.replace('_', ' ')
}

function markText(
  request: ReplayRequest,
  mark: StripMark | undefined,
  marks: StripMark[],
  total: number,
): string {
  const { call } = request
  return [
    `Request ${request.index + 1} of ${total}`,
    new Date(request.at).toLocaleTimeString(),
    mark ? ROLE_TEXT[mark.role] : undefined,
    mark ? placeText(mark, marks) : undefined,
    agentName(call.agent),
    call.decision,
    call.model,
    statusText(request),
  ]
    .filter(Boolean)
    .join(' · ')
}

/** A role's mark: a tall bar for an instruction, a capped one for a sub-agent, a short one for a tool turn, a ring for housekeeping. */
function RoleShape({
  role,
  x,
  width,
  baseline,
}: {
  role: ReplayRole
  x: number
  width: number
  baseline: number
}) {
  const color = ROLE_COLOR[role]
  const cx = x + width / 2
  const rx = Math.min(2, width / 2)
  if (role === 'housekeeping') {
    const r = Math.min(3.5, Math.max(2, width / 2 + 0.5))
    return (
      <circle
        cx={cx}
        cy={baseline - r - 1}
        r={r}
        fill="var(--surface)"
        stroke={color}
        strokeWidth={1.5}
      />
    )
  }
  if (role === 'tool') {
    return <rect x={x} y={baseline - 8} width={width} height={8} rx={rx} fill={color} />
  }
  if (role === 'subagent') {
    const d = Math.max(2.5, width / 2 + 1)
    return (
      <g fill={color}>
        <rect x={x} y={baseline - 12} width={width} height={12} rx={rx} />
        <path d={`M${cx} ${baseline - 18.5}l${d} ${d}l${-d} ${d}l${-d} ${-d}z`} />
      </g>
    )
  }
  return <rect x={x} y={baseline - 16} width={width} height={16} rx={rx} fill={color} />
}

/** The top of a role's mark above its baseline. */
const TOP: Record<ReplayRole, number> = { instruction: 16, subagent: 19, tool: 8, housekeeping: 8 }

/** A role's mark at legend size, for the legend and the request's badge. */
export function ReplayRoleGlyph({ role, className }: { role: ReplayRole; className?: string }) {
  return (
    <svg
      viewBox="0 0 10 20"
      width={6}
      height={12}
      className={cn('shrink-0', className)}
      aria-hidden="true"
    >
      <RoleShape role={role} x={2} width={6} baseline={20} />
    </svg>
  )
}

function LaneLabel({ lane, hidden }: { lane: StripLane; hidden: boolean }) {
  const title =
    LANE_TITLE[
      lane.kind === 'conversation'
        ? (lane.source ?? '')
        : lane.kind === 'agent' && hidden
          ? 'hidden'
          : lane.kind
    ]
  return (
    <li
      className="flex flex-col justify-center pr-2"
      style={{ height: LANE_HEIGHT }}
      title={title}
      data-lane={lane.kind}
    >
      <span className="flex min-w-0 items-center gap-1 text-[11px] font-medium leading-tight text-foreground">
        <span className="truncate">{lane.label}</span>
        {lane.source === 'derived' ? (
          <span className="shrink-0 rounded-sm border border-dashed border-border-strong px-1 text-[9px] font-normal leading-[13px] text-subtle-foreground">
            derived
          </span>
        ) : null}
      </span>
      {lane.detail ? (
        <span className="truncate text-[10px] leading-tight text-subtle-foreground">
          {lane.detail}
        </span>
      ) : null}
    </li>
  )
}

/**
 * The session's requests on its conversations' lanes, each marked by its role
 * (instruction, tool turn, sub-agent or housekeeping), with each instruction's
 * turn number and a bracket under its tool loop, a track of the model that
 * answered, and the routing memory's task segments. The playhead marks the
 * request in the replay; a click or the arrow keys move it, and a hover tells
 * the request's role, conversation and model.
 */
export default function InsightsSessionReplayStrip({
  requests,
  layout,
  segments,
  memory,
  current,
  onSeek,
}: {
  requests: ReplayRequest[]
  /** The session's lanes and each request's mark, from stripLayout. */
  layout: { lanes: StripLane[]; marks: StripMark[] }
  /** The routing memory's task segment of each request, from segmentTrack. */
  segments: SegmentMark[]
  /** What the memory lane shows for the requests in view. */
  memory: MemoryLane
  current: number
  onSeek: (index: number) => void
}) {
  const [ref, width] = useElementWidth<HTMLDivElement>(820)
  const [hover, setHover] = useState<number | null>(null)
  const colors = useMemo(() => modelPalette(requests), [requests])
  const total = requests.length
  const from = stripWindowStart(current, total)
  const shown = requests.slice(from, from + STRIP_WINDOW)
  const { lanes, laneOf } = useMemo(
    () => windowLanes(layout, from, from + STRIP_WINDOW),
    [from, layout],
  )
  const track = Math.max(120, width)
  const slot = track / Math.max(shown.length, 16)
  const bar = Math.max(1.5, Math.min(12, slot - (slot > 4 ? 2 : 0.5)))
  const lanesHeight = PAD_TOP + lanes.length * LANE_HEIGHT
  const modelTop = lanesHeight + 4
  const band = memory !== 'off' && memory !== 'unscored'
  const bandTop = modelTop + MODEL_HEIGHT + 6
  const height = (band ? bandTop + BAND_HEIGHT : modelTop + MODEL_HEIGHT) + 2
  const request = requests[current]
  const baselineOf = (lane: number) => PAD_TOP + ((laneOf.get(lane) ?? 0) + 1) * LANE_HEIGHT - BELOW
  const xOf = (offset: number) => (offset + 0.5) * slot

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

  // A bracket under each instruction's tool loop, from the instruction to its last tool turn.
  const loops = new Map<number, number>()
  shown.forEach((_, offset) => {
    const loopOf = layout.marks[from + offset]?.loopOf
    if (loopOf !== undefined && loopOf >= from) loops.set(loopOf, from + offset)
  })

  // Turn numbers where there's room, never crowding the one before in the lane.
  const numbered = new Set<number>()
  const lastNumber = new Map<number, number>()
  shown.forEach((_, offset) => {
    const mark = layout.marks[from + offset]
    if (mark?.turn === undefined) return
    const x = xOf(offset)
    if (x - (lastNumber.get(mark.lane) ?? -Infinity) < 14) return
    numbered.add(from + offset)
    lastNumber.set(mark.lane, x)
  })

  const offsetAt = (event: MouseEvent<HTMLDivElement>) => {
    const offset = Math.floor(
      (event.clientX - event.currentTarget.getBoundingClientRect().left) / slot,
    )
    return offset >= 0 && offset < shown.length ? offset : null
  }
  const onClick = (event: MouseEvent<HTMLDivElement>) => {
    const offset = offsetAt(event)
    if (offset !== null) onSeek(from + offset)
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

  const hovered = hover !== null ? requests[from + hover] : undefined
  const hoveredMark = hover !== null ? layout.marks[from + hover] : undefined
  const roles = ROLES.filter((role) =>
    layout.marks.slice(from, from + STRIP_WINDOW).some((mark) => mark.role === role),
  )
  const models = [...colors].filter(([model]) => shown.some((one) => one.call.model === model))
  const derived = lanes.some((lane) => lane.source === 'derived')

  return (
    <div className="flex flex-col gap-1.5" data-replay-strip>
      <div className="flex">
        <ul
          aria-label="Lanes of the strip"
          className="relative shrink-0"
          style={{ width: LABEL_WIDTH, height, paddingTop: PAD_TOP }}
        >
          {lanes.map((lane) => (
            <LaneLabel key={lane.key} lane={lane} hidden={memory === 'hidden'} />
          ))}
          <li
            className="absolute left-0 truncate pr-2 text-[11px] leading-none text-subtle-foreground"
            style={{ top: modelTop - 1 }}
            title="The model that answered each request"
          >
            Model
          </li>
          {band ? (
            <li
              className="absolute left-0 truncate pr-2 text-[11px] text-subtle-foreground"
              style={{ top: bandTop, height: BAND_HEIGHT, lineHeight: `${BAND_HEIGHT}px` }}
              title="The routing memory’s task segment of each request"
            >
              Memory
            </li>
          ) : null}
        </ul>
        <div
          ref={ref}
          role="slider"
          tabIndex={0}
          aria-label="Request in the replay"
          aria-valuemin={1}
          aria-valuemax={Math.max(1, total)}
          aria-valuenow={current + 1}
          aria-valuetext={
            request ? markText(request, layout.marks[current], layout.marks, total) : undefined
          }
          onKeyDown={onKeyDown}
          onClick={onClick}
          onMouseMove={(event) => setHover(offsetAt(event))}
          onMouseLeave={() => setHover(null)}
          className="relative min-w-0 flex-1 cursor-pointer rounded-lg focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/40"
        >
          <svg width={track} height={height} className="block" aria-hidden="true">
            {lanes.map((lane, index) => (
              <line
                key={lane.key}
                x1={0}
                x2={track}
                y1={PAD_TOP + (index + 1) * LANE_HEIGHT - BELOW + 0.5}
                y2={PAD_TOP + (index + 1) * LANE_HEIGHT - BELOW + 0.5}
                stroke="var(--border)"
                strokeDasharray={lane.source === 'derived' ? '3 3' : undefined}
              />
            ))}
            {hover !== null ? (
              <rect
                x={hover * slot}
                y={0}
                width={slot}
                height={height}
                fill="var(--foreground)"
                fillOpacity={0.05}
                rx={2}
              />
            ) : null}
            <g data-tool-loops>
              {[...loops].map(([instruction, last]) => {
                const mark = layout.marks[instruction]
                const b = baselineOf(mark.lane) + 2
                const x1 = xOf(instruction - from)
                const x2 = xOf(last - from)
                return (
                  <path
                    key={instruction}
                    d={`M${x1} ${b}V${b + 3}H${x2}V${b}`}
                    fill="none"
                    stroke={ROLE_COLOR.tool}
                    strokeOpacity={0.8}
                    strokeWidth={1.25}
                    opacity={instruction <= current ? 1 : 0.5}
                  />
                )
              })}
            </g>
            {shown.map((one, offset) => {
              const index = from + offset
              const mark = layout.marks[index]
              if (!mark) return null
              const baseline = baselineOf(mark.lane)
              const x = xOf(offset) - bar / 2
              const failed =
                one.call.lifecycle_state === 'failed' || one.call.lifecycle_state === 'aborted'
              const fellBack = one.call.markers?.includes('fallback')
              const top = baseline - TOP[mark.role]
              const played = index <= current
              return (
                <g key={one.recordId} data-request={index} data-role={mark.role}>
                  <g opacity={played ? 1 : 0.5}>
                    <RoleShape role={mark.role} x={x} width={bar} baseline={baseline} />
                    {failed || fellBack ? (
                      <rect
                        x={x}
                        y={top - 3}
                        width={bar}
                        height={2}
                        rx={1}
                        fill={failed ? 'var(--destructive)' : 'var(--warning)'}
                      />
                    ) : null}
                    <rect
                      x={offset * slot + 0.5}
                      y={modelTop}
                      width={Math.max(1, slot - 1)}
                      height={MODEL_HEIGHT}
                      rx={1}
                      fill={
                        one.call.model
                          ? (colors.get(one.call.model) ?? 'var(--chart-8)')
                          : 'var(--chart-8)'
                      }
                      fillOpacity={0.85}
                    />
                  </g>
                  {numbered.has(index) ? (
                    <text
                      x={xOf(offset)}
                      y={top - (failed || fellBack ? 5 : 2.5)}
                      fontSize={9.5}
                      fontWeight={600}
                      textAnchor="middle"
                      opacity={played ? 1 : 0.75}
                      className="fill-muted-foreground font-mono"
                    >
                      {mark.turn}
                    </text>
                  ) : null}
                </g>
              )
            })}
            {band ? (
              <g data-memory-band={memory}>
                {MEMORY_TEXT[memory] ? (
                  <text
                    x={4}
                    y={bandTop + BAND_HEIGHT - 3.5}
                    fontSize={10}
                    className="fill-subtle-foreground italic"
                  >
                    {MEMORY_TEXT[memory]}
                  </text>
                ) : null}
                {blocks.map((block) => {
                  const x = block.from * slot + 1
                  const blockWidth = (block.to - block.from + 1) * slot - 2
                  return (
                    <g key={`${block.from}-${block.segment}`} data-segment={block.segment}>
                      <title>{`Task segment ${block.segment}${block.returned ? ', returned to' : ''}`}</title>
                      <rect
                        x={x}
                        y={bandTop}
                        width={Math.max(2, blockWidth)}
                        height={BAND_HEIGHT - 2}
                        rx={3}
                        fill={segmentColor(block.segment)}
                        fillOpacity={0.28}
                        stroke={segmentColor(block.segment)}
                        strokeOpacity={0.7}
                      />
                      {blockWidth > 26 ? (
                        <text
                          x={x + 5}
                          y={bandTop + BAND_HEIGHT - 4.5}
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
            ) : null}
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
                  x1={xOf(current - from)}
                  x2={xOf(current - from)}
                  y1={0}
                  y2={height}
                  stroke="var(--primary)"
                  strokeWidth={1.5}
                />
              </g>
            ) : null}
          </svg>
          {hovered && hoveredMark && hover !== null ? (
            <div
              className="pointer-events-none absolute z-10 w-72 rounded-lg border border-border bg-popover p-2.5 text-xs text-popover-foreground shadow-lg"
              style={{
                top: height + 6,
                left: Math.max(0, Math.min(track - 288, xOf(hover) - 144)),
              }}
              data-replay-hover
            >
              <div className="flex items-center gap-1.5">
                <ReplayRoleGlyph role={hoveredMark.role} />
                <span className="font-medium text-foreground">{ROLE_TEXT[hoveredMark.role]}</span>
              </div>
              <div className="mt-0.5 text-muted-foreground">
                {placeText(hoveredMark, layout.marks)}
              </div>
              <div className="mt-1.5 flex min-w-0 items-center gap-1.5 text-muted-foreground">
                <span className="shrink-0">
                  {agentName(hovered.call.agent)}
                  {hovered.call.agent_type ? ` · ${hovered.call.agent_type}` : ''}
                </span>
                <ReplayModel name={hovered.call.model} fallback="no model" className="min-w-0" />
              </div>
              <div className="mt-1 font-mono text-[11px] tabular-nums text-subtle-foreground">
                {[
                  hovered.call.decision,
                  hovered.call.effort,
                  statusText(hovered),
                  formatLatency(hovered.call.duration_ms),
                  new Date(hovered.at).toLocaleTimeString(),
                ]
                  .filter(Boolean)
                  .join(' · ')}
              </div>
              <div className="mt-1 text-[11px] text-subtle-foreground">
                Request {from + hover + 1} of {total}
                {hoveredMark.source === 'derived' ? ' · conversation derived by the Router' : ''}
              </div>
            </div>
          ) : null}
        </div>
      </div>
      <div
        className="flex items-center justify-between gap-3 font-mono text-[10.5px] tabular-nums text-subtle-foreground"
        style={{ paddingLeft: LABEL_WIDTH }}
      >
        <span>
          {shown[0] ? new Date(shown[0].at).toLocaleTimeString() : ''}
          {from > 0 ? ` · from request ${from + 1}` : ''}
        </span>
        <span className={cn(total > STRIP_WINDOW ? 'inline' : 'hidden')}>
          requests {from + 1}–{Math.min(total, from + STRIP_WINDOW)} of {total}
        </span>
        <span>{shown.length ? new Date(shown[shown.length - 1].at).toLocaleTimeString() : ''}</span>
      </div>
      <ul
        aria-label="Legend"
        className="flex flex-wrap items-center gap-x-3.5 gap-y-1 text-[11px] text-muted-foreground"
        style={{ paddingLeft: LABEL_WIDTH }}
      >
        {roles.map((role) => (
          <li key={role} className="inline-flex items-center gap-1.5">
            <ReplayRoleGlyph role={role} />
            {ROLE_TEXT[role]}
          </li>
        ))}
        {loops.size ? (
          <li className="inline-flex items-center gap-1.5">
            <svg width={16} height={8} aria-hidden="true">
              <path d="M1 1V5H15V1" fill="none" stroke={ROLE_COLOR.tool} strokeWidth={1.25} />
            </svg>
            tool loop
          </li>
        ) : null}
        {derived ? (
          <li className="inline-flex items-center gap-1.5" title={LANE_TITLE.derived}>
            <svg width={16} height={8} aria-hidden="true">
              <line
                x1={0}
                x2={16}
                y1={4}
                y2={4}
                stroke="var(--border-strong)"
                strokeDasharray="3 3"
              />
            </svg>
            derived: keyed on how the conversation starts
          </li>
        ) : null}
        {models.map(([model, color]) => (
          <li key={model} className="inline-flex min-w-0 items-center gap-1.5">
            <span className="size-2 shrink-0 rounded-sm" style={{ background: color }} />
            <ReplayModel name={model} size={12} className="max-w-40" />
          </li>
        ))}
        {MEMORY_NOTE[memory] ? (
          <li className="basis-full italic text-subtle-foreground">{MEMORY_NOTE[memory]}</li>
        ) : null}
      </ul>
    </div>
  )
}
