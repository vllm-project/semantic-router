import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { useMotionValueEvent, useReducedMotion } from 'framer-motion'
import {
  ChevronsLeft,
  ChevronsRight,
  ExternalLink,
  Keyboard,
  Pause,
  Play,
  RotateCcw,
  StepBack,
  StepForward,
  Waypoints,
} from 'lucide-react'
import { Link } from 'react-router-dom'

import { useFlowClock } from '../components/flow/useFlowClock'
import {
  Badge,
  Button,
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  Segmented,
  Skeleton,
  Tooltip,
  cn,
} from '../ui'

import { formatLatency } from './insightsDisplayFormat'
import type { RunCall } from './insightsRunTypes'
import InsightsSessionReplayDetail, { ReplayModel } from './InsightsSessionReplayDetail'
import { useReplayRecords } from './insightsSessionReplayData'
import {
  STAGE_IDS,
  buildRequests,
  buildStages,
  stageContext,
  type StageId,
} from './insightsSessionReplayModel'
import InsightsSessionReplayPipeline from './InsightsSessionReplayPipeline'
import {
  buildSchedule,
  phaseAt,
  settleAt,
  stageIndexAt,
  stepStage,
} from './insightsSessionReplaySchedule'
import {
  ROLE_TEXT,
  agentName,
  memoryLane,
  placeText,
  stripLayout,
} from './insightsSessionReplayConversations'
import InsightsSessionReplayStrip, { ReplayRoleGlyph } from './InsightsSessionReplayStrip'
import { STRIP_WINDOW, segmentTrack, stripWindowStart } from './insightsSessionReplayVisuals'

export const REPLAY_SPEEDS = [0.5, 1, 2, 4] as const
/** Requests read ahead of the one playing, so playback rarely waits. */
const READ_AHEAD = 6

const KEYS: [string, string][] = [
  ['Space', 'Play or pause'],
  ['← →', 'Previous or next stage'],
  ['Shift ← →', 'Previous or next request'],
  ['Home End', 'First or last request'],
  ['1–4', 'Speed 0.5×, 1×, 2×, 4×'],
  ['Esc', 'Follow the packet again'],
]

/**
 * A session's routing replay: each request travels the Router's stages as a
 * packet, from the session's memory through its signals, decision, session
 * policy and selection to the upstream call, its response and the memory
 * update, each stage timed by what Replay recorded. Labels and numbers only.
 */
export default function InsightsSessionReplay({
  sessionId,
  calls,
  autoplay = false,
  startAt,
  memoryPath,
  onOpenRecord,
}: {
  sessionId: string
  calls: RunCall[]
  autoplay?: boolean
  /** The session's Memory view, for a Router that names the session there. */
  memoryPath?: string
  /** The record the replay opens on; the session's first request otherwise. */
  startAt?: string
  onOpenRecord?: (recordId: string) => void
}) {
  const reduced = Boolean(useReducedMotion())
  const requests = useMemo(() => buildRequests(calls), [calls])
  const replay = useReplayRecords(sessionId, calls)
  const [index, setIndex] = useState(() => {
    const at = startAt ? requests.findIndex((request) => request.recordId === startAt) : -1
    return Math.max(0, at)
  })
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState<number>(1)
  const [focus, setFocus] = useState<StageId | null>(null)
  const [stageIndex, setStageIndex] = useState(0)
  const [arrived, setArrived] = useState(false)
  const region = useRef<HTMLDivElement>(null)

  const request = requests[Math.min(index, requests.length - 1)]
  const record = request ? replay.records.get(request.recordId) : undefined
  const missing = request ? replay.missing.has(request.recordId) : false
  const stages = useMemo(
    () =>
      request && record
        ? buildStages(record, stageContext(sessionId, requests, replay.records, request.index))
        : undefined,
    [record, replay.records, request, requests, sessionId],
  )
  const schedule = useMemo(() => buildSchedule(stages, reduced), [reduced, stages])
  const segments = useMemo(() => segmentTrack(requests, replay.records), [replay.records, requests])
  const layout = useMemo(() => stripLayout(requests, replay.records), [replay.records, requests])
  const from = stripWindowStart(index, requests.length)
  const memory = useMemo(
    () =>
      memoryLane(
        requests.slice(from, from + STRIP_WINDOW),
        replay.records,
        segments.slice(from, from + STRIP_WINDOW),
      ),
    [from, replay.records, requests, segments],
  )
  const waterfall = useMemo(
    () =>
      STAGE_IDS.flatMap((id) => {
        const stage = stages?.[id]
        return stage?.startMs !== undefined && stage.ms !== undefined
          ? [{ id, start: stage.startMs, end: stage.startMs + stage.ms }]
          : []
      }),
    [stages],
  )

  const last = requests.length - 1
  const onEnd = useCallback(() => {
    if (index < last) setIndex(index + 1)
    else setPlaying(false)
  }, [index, last])
  const clock = useFlowClock({
    duration: schedule.duration,
    playing: playing && Boolean(stages),
    speed,
    onEnd,
  })
  const { time, seek } = clock

  const place = useCallback(
    (at: number) => {
      const phase = phaseAt(schedule, at)
      setStageIndex(stageIndexAt(schedule, at))
      setArrived(phase.kind !== 'travel')
    },
    [schedule],
  )
  useMotionValueEvent(time, 'change', place)

  // A new request starts its packet at the entry, unless a step across requests landed it on a stage.
  const landing = useRef<'first' | 'last' | null>(null)
  useEffect(() => {
    const at =
      landing.current === 'first'
        ? settleAt(schedule, 0)
        : landing.current === 'last'
          ? settleAt(schedule, STAGE_IDS.length - 1)
          : 0
    landing.current = null
    seek(at)
    place(at)
    // eslint-disable-next-line react-hooks/exhaustive-deps -- runs once per request; the schedule follows it
  }, [index, sessionId])

  useEffect(() => {
    if (!requests.length) return
    replay.ensure(requests.slice(index, index + READ_AHEAD).map((one) => one.recordId))
  }, [index, replay, requests])

  // The strip groups the requests in view by their records' conversations.
  const { ensure } = replay
  useEffect(() => {
    ensure(requests.slice(from, from + STRIP_WINDOW).map((one) => one.recordId))
  }, [ensure, from, requests])

  useEffect(() => {
    if (!autoplay || !requests.length) return
    region.current?.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' })
    region.current?.focus({ preventScroll: true })
    setPlaying(true)
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once, when the session's calls arrive
  }, [autoplay, requests.length > 0])

  // A missing record can't play; move past it.
  useEffect(() => {
    if (playing && missing && index < last) setIndex(index + 1)
  }, [index, last, missing, playing])

  const goTo = (next: number, land: 'first' | 'last' | null = null) => {
    const clamped = Math.max(0, Math.min(last, next))
    if (clamped === index) {
      const at =
        land === 'first'
          ? settleAt(schedule, 0)
          : land === 'last'
            ? settleAt(schedule, STAGE_IDS.length - 1)
            : 0
      seek(at)
      place(at)
      return
    }
    landing.current = land
    setIndex(clamped)
  }
  const step = (delta: number) => {
    setPlaying(false)
    setFocus(null)
    const target = stepStage(schedule, time.get(), delta)
    if (target !== null) {
      seek(settleAt(schedule, target))
      place(settleAt(schedule, target))
    } else if (delta > 0 && index < last) {
      goTo(index + 1, 'first')
    } else if (delta < 0 && index > 0) {
      goTo(index - 1, 'last')
    }
  }
  const stepRequest = (delta: number) => {
    setPlaying(false)
    goTo(index + delta)
  }
  const toggle = () => {
    if (playing) {
      setPlaying(false)
      return
    }
    setFocus(null)
    if (index >= last && time.get() >= schedule.duration) goTo(0)
    else if (time.get() >= schedule.duration) goTo(index + 1)
    setPlaying(requests.length > 0)
  }
  const chooseStage = (id: StageId) => {
    setPlaying(false)
    setFocus(id)
    const target = settleAt(schedule, STAGE_IDS.indexOf(id))
    seek(target)
    place(target)
  }

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const target = event.target instanceof HTMLElement ? event.target : null
    if (target?.closest('input, select, textarea, [role="slider"]')) return
    // a focused button or link takes its own Space and Enter
    if ((event.key === ' ' || event.key === 'Enter') && target?.closest('button, a, summary'))
      return
    const speeds: Record<string, number> = { '1': 0.5, '2': 1, '3': 2, '4': 4 }
    if (event.key === ' ' || event.key === 'k') toggle()
    else if (event.key === 'ArrowRight' && event.shiftKey) stepRequest(1)
    else if (event.key === 'ArrowLeft' && event.shiftKey) stepRequest(-1)
    else if (event.key === ']') stepRequest(1)
    else if (event.key === '[') stepRequest(-1)
    else if (event.key === 'ArrowRight') step(1)
    else if (event.key === 'ArrowLeft') step(-1)
    else if (event.key === 'Home') {
      setPlaying(false)
      goTo(0)
    } else if (event.key === 'End') {
      setPlaying(false)
      goTo(last)
    } else if (event.key in speeds) setSpeed(speeds[event.key])
    else if (event.key === 'Escape') setFocus(null)
    else return
    event.preventDefault()
  }

  const shown: StageId = focus ?? STAGE_IDS[Math.min(stageIndex, STAGE_IDS.length - 1)]
  const atEnd = index >= last && stageIndex >= STAGE_IDS.length
  const recorded = Object.keys(record?.route_diagnostics?.stage_timings ?? {}).length > 0
  const call = request?.call
  const mark = request ? layout.marks[request.index] : undefined

  return (
    <Card className="mb-5 scroll-mt-6 overflow-hidden" id="session-replay">
      <CardHeader>
        <CardTitle>Routing replay</CardTitle>
        <CardDescription className="col-start-1">
          Each request of the session travels the Router’s stages: its memory, signals, decision,
          session policy, selection, upstream call, response and memory update. A stage’s dwell
          follows its recorded time; dashed stations were skipped.
        </CardDescription>
        <CardAction className="flex items-center gap-1.5 max-sm:col-start-1 max-sm:row-span-1 max-sm:row-start-3 max-sm:justify-self-start">
          <Button
            variant="ghost"
            size="icon-xs"
            aria-label="Previous request"
            title="Previous request (Shift ←)"
            disabled={index <= 0}
            onClick={() => stepRequest(-1)}
          >
            <ChevronsLeft />
          </Button>
          <Button
            variant="ghost"
            size="icon-xs"
            aria-label="Previous stage"
            title="Previous stage (←)"
            disabled={index <= 0 && stageIndex <= 0}
            onClick={() => step(-1)}
          >
            <StepBack />
          </Button>
          <Button
            size="icon-sm"
            className="rounded-full shadow-sm"
            aria-label={
              playing ? 'Pause the replay' : atEnd ? 'Replay from the start' : 'Play the replay'
            }
            aria-pressed={playing}
            title={playing ? 'Pause (Space)' : 'Play (Space)'}
            disabled={!requests.length}
            onClick={toggle}
          >
            {playing ? (
              <Pause className="size-4" />
            ) : atEnd ? (
              <RotateCcw className="size-4" />
            ) : (
              <Play className="size-4 translate-x-px" />
            )}
          </Button>
          <Button
            variant="ghost"
            size="icon-xs"
            aria-label="Next stage"
            title="Next stage (→)"
            disabled={atEnd}
            onClick={() => step(1)}
          >
            <StepForward />
          </Button>
          <Button
            variant="ghost"
            size="icon-xs"
            aria-label="Next request"
            title="Next request (Shift →)"
            disabled={index >= last}
            onClick={() => stepRequest(1)}
          >
            <ChevronsRight />
          </Button>
          <Segmented
            aria-label="Replay speed"
            size="sm"
            value={String(speed)}
            onValueChange={(value) => setSpeed(Number(value))}
            options={REPLAY_SPEEDS.map((value) => ({ value: String(value), label: `${value}×` }))}
          />
          <Tooltip
            content={
              <dl className="grid grid-cols-[auto_auto] gap-x-3 gap-y-0.5 text-xs">
                {KEYS.map(([key, text]) => (
                  <div key={key} className="contents">
                    <dt className="font-mono">{key}</dt>
                    <dd>{text}</dd>
                  </div>
                ))}
              </dl>
            }
          >
            <span
              className="grid size-7 place-items-center text-subtle-foreground"
              aria-label="Keyboard shortcuts"
              role="img"
            >
              <Keyboard className="size-4" />
            </span>
          </Tooltip>
          {memoryPath ? (
            <Button variant="outline" size="xs" asChild>
              <Link
                to={memoryPath}
                aria-label="Open this session in Memory"
                title="Open this session in Memory"
              >
                <Waypoints />
                Memory
              </Link>
            </Button>
          ) : null}
        </CardAction>
      </CardHeader>
      <CardContent>
        <div
          ref={region}
          role="region"
          aria-label="Routing replay"
          aria-roledescription="replay"
          tabIndex={0}
          onKeyDown={onKeyDown}
          className="flex flex-col gap-4 rounded-lg focus-visible:outline-none focus-visible:ring-[3px] focus-visible:ring-ring/30"
          data-playing={playing || undefined}
          data-request={index}
          data-stage={shown}
        >
          {!requests.length ? (
            <Skeleton className="h-40 w-full rounded-xl" />
          ) : (
            <>
              <InsightsSessionReplayStrip
                requests={requests}
                layout={layout}
                segments={segments}
                memory={memory}
                current={index}
                onSeek={(next) => {
                  setPlaying(false)
                  goTo(next)
                }}
              />
              {call ? (
                <div
                  className="flex flex-wrap items-center gap-x-3 gap-y-1.5 border-t border-border pt-3 text-[12.5px]"
                  data-replay-request={request.recordId}
                >
                  <span className="font-mono text-[12px] tabular-nums text-foreground">
                    Request {index + 1}
                    <span className="text-subtle-foreground"> / {requests.length}</span>
                  </span>
                  {mark ? (
                    <Badge size="sm" tone="outline" className="gap-1.5">
                      <ReplayRoleGlyph role={mark.role} />
                      {ROLE_TEXT[mark.role]}
                    </Badge>
                  ) : null}
                  {mark ? (
                    <span className="text-muted-foreground" data-replay-place>
                      {placeText(mark, layout.marks)}
                    </span>
                  ) : null}
                  <span className="text-muted-foreground">
                    {agentName(call.agent)}
                    {call.agent_type ? ` · ${call.agent_type}` : ''}
                  </span>
                  <span className="font-mono text-[11.5px] tabular-nums text-subtle-foreground">
                    {new Date(request.at).toLocaleTimeString()}
                  </span>
                  {call.decision ? (
                    <span className="font-mono text-[11.5px] text-muted-foreground">
                      {call.decision}
                    </span>
                  ) : null}
                  <ReplayModel name={call.model} fallback="no model" className="max-w-56" />
                  {call.effort ? (
                    <span className="font-mono text-[11.5px] text-muted-foreground">
                      {call.effort}
                    </span>
                  ) : null}
                  <span className="font-mono text-[11.5px] tabular-nums text-subtle-foreground">
                    {formatLatency(call.duration_ms)}
                  </span>
                  {onOpenRecord ? (
                    <Button
                      variant="ghost"
                      size="xs"
                      className="ml-auto h-6 text-muted-foreground"
                      onClick={() => onOpenRecord(request.recordId)}
                    >
                      <ExternalLink />
                      Open request
                    </Button>
                  ) : null}
                </div>
              ) : null}
              <div
                className={cn('transition-opacity duration-300', !stages && 'opacity-60')}
                aria-busy={!stages || undefined}
              >
                <InsightsSessionReplayPipeline
                  stages={stages}
                  schedule={schedule}
                  time={time}
                  stageIndex={stageIndex}
                  arrived={arrived}
                  focus={focus}
                  onFocus={chooseStage}
                  reduced={reduced}
                />
              </div>
              {missing ? (
                <p className="text-[12.5px] italic text-subtle-foreground">
                  Replay no longer holds this request’s record: it may have expired.
                </p>
              ) : replay.error && !record ? (
                <p className="text-[12.5px] text-destructive-foreground">{replay.error}</p>
              ) : null}
              <div
                className="min-h-[288px] rounded-xl border border-border bg-surface-subtle/50 p-4"
                data-replay-detail={shown}
              >
                <InsightsSessionReplayDetail
                  key={`${request.recordId}:${shown}`}
                  stage={stages?.[shown]}
                  id={shown}
                  following={focus === null}
                  reduced={reduced}
                  waterfall={waterfall}
                />
              </div>
              {stages ? (
                <p className="text-[11.5px] text-subtle-foreground">
                  {recorded
                    ? 'Stage times as the Router recorded them, from the record’s timestamp, which it takes after routing. The upstream call waits for its first byte; the response receives the rest.'
                    : 'This record holds no stage times (a Router from before stage timing), so the Router’s own stages are paced evenly; the upstream call reads the request’s end-to-end time, or its fallback attempts’.'}
                </p>
              ) : null}
            </>
          )}
        </div>
      </CardContent>
    </Card>
  )
}
