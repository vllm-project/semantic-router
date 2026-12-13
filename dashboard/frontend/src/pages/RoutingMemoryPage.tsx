import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useReducedMotion } from 'framer-motion'
import {
  ChartGantt,
  LayoutDashboard,
  Minus,
  RefreshCw,
  Rows3,
  TrendingDown,
  TrendingUp,
  Waypoints,
  Workflow,
} from 'lucide-react'

import {
  Alert,
  Badge,
  Button,
  Card,
  EmptyState,
  IconTile,
  PageContainer,
  PageHeader,
  Segmented,
  Skeleton,
  cn,
} from '../ui'
import RoutingMemoryAnatomy from './RoutingMemoryAnatomy'
import RoutingMemoryFleet from './RoutingMemoryFleet'
import { SegmentGraph, TransitionSankey } from './RoutingMemoryGraph'
import { SessionHero, SessionKpis } from './RoutingMemoryKpis'
import { HarnessLabel, HarnessMark, LiveDot } from '../components/marks/BrandMarks'
import { ModelProvidersProvider } from '../components/marks/modelProviders'
import RoutingMemoryPlayback from './RoutingMemoryPlayback'
import RoutingMemoryTimeline from './RoutingMemoryTimeline'
import {
  RoutingMemoryError,
  fetchRoutingMemory,
  fleetUrl,
  sessionUrl,
  sessionsUrl,
  useRoutingMemoryResource,
} from './routingMemoryApi'
import { timeAgo, useNow } from './insightsDisplayFormat'
import {
  DEFAULT_SESSION_WINDOW,
  SESSION_WINDOW_TEXT,
  SESSION_WINDOWS,
  currentMinute,
  readSessionWindow,
  sessionWindowSince,
} from './sessionWindows'
import { harnessName } from '../components/marks/brandMarks'
import {
  deltaLabel,
  formatUsd,
  harnessOptions,
  initialTurn,
  modelColorsOf,
} from './routingMemoryLayout'
import { usePlayback } from './routingMemoryPlayback'
import {
  SAMPLE_MODEL_PROVIDERS,
  sampleFleet,
  sampleSessionView,
  sampleSessions,
} from './routingMemorySample'
import type {
  FleetView,
  SessionListResponse,
  SessionSummary,
  SessionView,
} from './routingMemoryTypes'

const SAMPLE_LIST = (): SessionListResponse => ({ sessions: sampleSessions(), next_cursor: null })
const SAMPLE_FLEET = (): FleetView => sampleFleet()

type PageView = 'session' | 'fleet'
type SessionTab = 'timeline' | 'graph'

function readView(value: string | null): PageView {
  return value === 'fleet' ? 'fleet' : 'session'
}

function readTab(value: string | null): SessionTab {
  return value === 'graph' ? 'graph' : 'timeline'
}

function relative(iso: string): string {
  const seconds = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000)
  if (seconds < 90) return 'just now'
  if (seconds < 5400) return `${Math.round(seconds / 60)} min ago`
  if (seconds < 172800) return `${Math.round(seconds / 3600)} h ago`
  if (seconds < 604800) return `${Math.round(seconds / 86400)} d ago`
  return new Date(iso).toLocaleDateString()
}

/**
 * A view's entrance, a short fade and rise in CSS. Unlike a presence wrapper
 * it gives the charts under it no context to re-render on, and the theme's
 * reduced-motion rule stops it.
 */
const ENTRANCE = 'animate-in fade-in-0 slide-in-from-bottom-2 duration-300 ease-out'

function DeltaPill({ actual, best }: { actual: number; best: number }) {
  const delta = deltaLabel(actual, best)
  const Icon = delta.tone === 'better' ? TrendingDown : delta.tone === 'worse' ? TrendingUp : Minus
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 font-mono text-[11px] font-medium tabular-nums',
        delta.tone === 'better' && 'bg-success-soft text-success-foreground',
        delta.tone === 'worse' && 'bg-warning-soft text-warning-foreground',
        delta.tone === 'same' && 'text-muted-foreground',
      )}
    >
      <Icon aria-hidden="true" className="size-3" strokeWidth={2.4} />
      {delta.text}
    </span>
  )
}

function SessionList({
  sessions,
  selected,
  onSelect,
  more,
}: {
  sessions: SessionSummary[]
  selected: string | null
  onSelect: (ref: string) => void
  more: { available: boolean; loading: boolean; error: string | null; load: () => void }
}) {
  const maxTurns = Math.max(...sessions.map((session) => session.turns), 1)
  const onRowKey = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    const next = event.key === 'ArrowDown' ? index + 1 : event.key === 'ArrowUp' ? index - 1 : null
    if (next === null || next < 0 || next >= sessions.length) return
    event.preventDefault()
    onSelect(sessions[next].session_ref)
    const rows = event.currentTarget
      .closest('tbody')
      ?.querySelectorAll<HTMLButtonElement>('button[data-session]')
    rows?.[next]?.focus()
  }
  return (
    <Card className="gap-0 overflow-hidden py-0">
      <div className="max-h-80 overflow-auto">
        <table className="w-full text-sm">
          <caption className="sr-only">Sessions with routing memory, newest first</caption>
          <thead className="sticky top-0 z-10 bg-card/95 text-[11px] uppercase tracking-[0.06em] text-subtle-foreground backdrop-blur">
            <tr className="border-b border-border">
              <th scope="col" className="px-4 py-2.5 text-left font-medium">
                Session
              </th>
              <th scope="col" className="px-2 py-2.5 text-left font-medium">
                Harness
              </th>
              <th scope="col" className="px-2 py-2.5 text-right font-medium">
                Turns
              </th>
              <th scope="col" className="px-2 py-2.5 text-right font-medium">
                Cost
              </th>
              <th scope="col" className="px-2 py-2.5 text-right font-medium">
                vs best
              </th>
              <th scope="col" className="px-2 py-2.5 text-right font-medium">
                Switches
              </th>
              <th scope="col" className="px-4 py-2.5 text-right font-medium">
                Last turn
              </th>
            </tr>
          </thead>
          <tbody>
            {sessions.map((session, index) => {
              const active = session.session_ref === selected
              return (
                <tr
                  key={session.session_ref}
                  className={cn(
                    'group cursor-pointer border-b border-border/60 transition-colors last:border-0 hover:bg-accent/50',
                    active && 'bg-primary-soft/70 hover:bg-primary-soft/80',
                  )}
                  onClick={() => onSelect(session.session_ref)}
                  aria-selected={active}
                >
                  <td className="relative px-4 py-2">
                    <span
                      aria-hidden="true"
                      className={cn(
                        'absolute inset-y-1 left-0 w-0.5 rounded-full bg-primary transition-opacity',
                        active ? 'opacity-100' : 'opacity-0',
                      )}
                    />
                    <button
                      type="button"
                      data-session={session.session_ref}
                      className="inline-flex items-center gap-2 rounded-sm font-mono text-xs text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring"
                      onClick={(event) => {
                        event.stopPropagation()
                        onSelect(session.session_ref)
                      }}
                      onKeyDown={(event) => onRowKey(event, index)}
                    >
                      {session.live ? (
                        <span title="Memory still held" className="inline-flex">
                          <LiveDot live />
                        </span>
                      ) : (
                        <span className="size-2" />
                      )}
                      {session.session_ref}
                    </button>
                  </td>
                  <td
                    className={cn('px-2 py-2 text-xs', !session.harness && 'text-muted-foreground')}
                  >
                    <HarnessLabel harness={session.harness} size={15} />
                  </td>
                  <td className="px-2 py-2 text-right">
                    <span className="inline-flex items-center justify-end gap-2">
                      <span
                        aria-hidden="true"
                        className="hidden h-1 w-12 overflow-hidden rounded-full bg-muted sm:block"
                      >
                        <span
                          className="block h-full rounded-full bg-chart-3/70"
                          style={{ width: `${(session.turns / maxTurns) * 100}%` }}
                        />
                      </span>
                      <span className="w-7 font-mono text-xs tabular-nums">{session.turns}</span>
                    </span>
                  </td>
                  <td className="px-2 py-2 text-right font-mono text-xs tabular-nums">
                    {formatUsd(session.cost_usd.actual)}
                  </td>
                  <td className="px-2 py-2 text-right">
                    <DeltaPill
                      actual={session.cost_usd.actual}
                      best={session.cost_usd.always_best}
                    />
                  </td>
                  <td className="px-2 py-2 text-right font-mono text-xs tabular-nums">
                    {session.switches}
                  </td>
                  <td className="px-4 py-2 text-right text-xs text-muted-foreground">
                    {relative(session.last_at)}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <div className="flex items-center justify-between gap-3 border-t border-border px-4 py-2 text-xs text-muted-foreground">
        <span>
          {sessions.length.toLocaleString()} {sessions.length === 1 ? 'session' : 'sessions'}, the
          latest first · ↑↓ to move
        </span>
        {more.error ? <span className="text-destructive-foreground">{more.error}</span> : null}
        {more.available ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={more.loading}
            onClick={more.load}
          >
            {more.loading ? 'Loading…' : 'Load more'}
          </Button>
        ) : null}
      </div>
    </Card>
  )
}

function SessionSkeleton() {
  return (
    <div className="flex flex-col gap-4" aria-busy="true" aria-label="Loading the session">
      <Skeleton className="h-[84px] rounded-xl" />
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-5">
        {Array.from({ length: 5 }, (_, index) => (
          <Skeleton key={index} className="h-[148px] rounded-xl" />
        ))}
      </div>
      <Card className="gap-3 p-5">
        <Skeleton className="h-4 w-40" />
        <Skeleton className="h-10 rounded-lg" />
        {[28, 48, 66, 44, 66, 96, 30, 50, 74].map((height, index) => (
          <div key={index} className="flex items-center gap-4">
            <Skeleton className="h-3 w-28" />
            <Skeleton className="flex-1 rounded-md" style={{ height: Math.round(height * 0.55) }} />
          </div>
        ))}
      </Card>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)_minmax(0,1fr)]">
        {Array.from({ length: 3 }, (_, index) => (
          <Skeleton key={index} className="h-[420px] rounded-xl" />
        ))}
      </div>
    </div>
  )
}

function ListSkeleton() {
  return (
    <div className="flex flex-col gap-4" aria-busy="true" aria-label="Loading sessions">
      <div className="flex gap-3">
        <Skeleton className="h-8 w-80 rounded-lg" />
        <Skeleton className="h-8 w-56 rounded-lg" />
      </div>
      <Card className="gap-0 p-0">
        {Array.from({ length: 6 }, (_, index) => (
          <div
            key={index}
            className="flex items-center gap-4 border-b border-border/60 px-4 py-3 last:border-0"
          >
            <Skeleton className="h-3 w-36" />
            <Skeleton className="h-3 w-24" />
            <span className="flex-1" />
            <Skeleton className="h-3 w-16" />
            <Skeleton className="h-3 w-12" />
          </div>
        ))}
      </Card>
      <SessionSkeleton />
    </div>
  )
}

function FleetSkeleton() {
  return (
    <div className="flex flex-col gap-4" aria-busy="true" aria-label="Loading the fleet view">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {Array.from({ length: 4 }, (_, index) => (
          <Skeleton key={index} className="h-[118px] rounded-xl" />
        ))}
      </div>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {Array.from({ length: 4 }, (_, index) => (
          <Skeleton key={index} className="h-[360px] rounded-xl" />
        ))}
      </div>
    </div>
  )
}

function SessionDetail({
  sessionRef,
  sample,
  refreshKey,
  onSettled,
}: {
  sessionRef: string
  sample: boolean
  /** Changes when the page's Refresh runs, so the open session is read again too. */
  refreshKey: number
  /** Called once the session has loaded or failed, so slower reads can wait for it. */
  onSettled?: (sessionRef: string) => void
}) {
  const [params, setParams] = useSearchParams()
  const tab = readTab(params.get('tab'))
  const sampleView = useCallback((): SessionView => sampleSessionView(sessionRef), [sessionRef])
  const resource = useRoutingMemoryResource<SessionView>(
    sample ? null : sessionUrl(sessionRef),
    'the session',
    sample ? sampleView : null,
  )
  const reload = resource.refresh
  const seenRefresh = useRef(refreshKey)
  useEffect(() => {
    if (seenRefresh.current === refreshKey) return
    seenRefresh.current = refreshKey
    reload()
  }, [refreshKey, reload])
  const settled = !resource.loading
  useEffect(() => {
    if (settled) onSettled?.(sessionRef)
  }, [settled, sessionRef, onSettled])
  const view = resource.data
  const [selected, setSelected] = useState<number | null>(null)
  useEffect(() => {
    setSelected(view ? initialTurn(view) : null)
  }, [view])
  const modelColors = useMemo(
    () => (view ? modelColorsOf(view) : new Map<string, string>()),
    [view],
  )
  const playback = usePlayback(view?.turns.length ?? 0, selected, setSelected)

  if (resource.loading && !view) return <SessionSkeleton />
  if (resource.error || !view) {
    return (
      <div role="alert">
        <Alert
          tone="danger"
          title="This session's memory could not load"
          actions={
            <Button variant="outline" size="sm" onClick={resource.refresh}>
              Try again
            </Button>
          }
        >
          {resource.error?.message ?? 'No data.'}
        </Alert>
      </div>
    )
  }
  if (view.turns.length === 0) {
    return (
      <EmptyState
        icon={Waypoints}
        title="No turns recorded yet"
        description="The session has memory but no decision trace to draw."
        compact
      />
    )
  }
  const setTab = (value: SessionTab) => {
    playback.pause()
    setParams(
      (current) => {
        const next = new URLSearchParams(current)
        if (value === 'timeline') next.delete('tab')
        else next.set('tab', value)
        return next
      },
      { replace: true },
    )
  }
  const turn = selected !== null ? view.turns[selected] : null
  return (
    <div className={cn('flex flex-col gap-4', ENTRANCE)}>
      <SessionHero view={view} modelColors={modelColors} />
      <SessionKpis view={view} modelColors={modelColors} />
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Segmented
          aria-label="Session view"
          value={tab}
          onValueChange={setTab}
          options={[
            {
              value: 'timeline',
              label: 'Timeline',
              icon: <ChartGantt aria-hidden="true" className="size-3.5" />,
            },
            {
              value: 'graph',
              label: 'Graph',
              icon: <Workflow aria-hidden="true" className="size-3.5" />,
            },
          ]}
        />
        <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
          <HarnessMark harness={view.summary.harness} size={14} />
          {harnessName(view.summary.harness)} · {view.turns.length} turns · {view.segments.length}{' '}
          {view.segments.length === 1 ? 'task segment' : 'task segments'}
        </span>
      </div>
      {tab === 'timeline' ? (
        <div key="timeline" className={cn('flex flex-col gap-4', ENTRANCE)}>
          <RoutingMemoryTimeline
            view={view}
            modelColors={modelColors}
            selected={selected}
            onSelect={setSelected}
            onTogglePlay={playback.toggle}
            toolbar={
              <RoutingMemoryPlayback
                playback={playback}
                turns={view.turns}
                selected={selected}
                onSelect={setSelected}
              />
            }
          />
          {turn ? (
            <RoutingMemoryAnatomy
              turn={turn}
              scope={view.summary.session_ref}
              harness={view.summary.harness}
            />
          ) : null}
        </div>
      ) : (
        <div key="graph" className={cn('grid grid-cols-1 gap-4 xl:grid-cols-2', ENTRANCE)}>
          <SegmentGraph view={view} modelColors={modelColors} />
          <TransitionSankey view={view} modelColors={modelColors} />
        </div>
      )}
    </div>
  )
}

function Unavailable({ onSample }: { onSample: () => void }) {
  return (
    <EmptyState
      icon={Waypoints}
      tone="violet"
      title="This Router does not serve routing memory"
      description="The page reads the Router's routing-memory API (/api/v1/observability/routing-memory), which a Router with session routing memory enabled serves. You can explore the page with sample data meanwhile."
      actions={
        <Button type="button" variant="outline" size="sm" onClick={onSample}>
          Preview with sample data
        </Button>
      }
    />
  )
}

/**
 * When the answer's scan finished, once the Router reads routing memory from a
 * scan it refreshes in the background; nothing from a Router that scans per
 * request.
 */
function RefreshedStamp({ at }: { at?: string }) {
  const now = useNow(30_000)
  const time = at ? Date.parse(at) : Number.NaN
  if (!Number.isFinite(time)) return null
  return (
    <span
      className="whitespace-nowrap text-xs text-muted-foreground tabular-nums"
      title={`The Router's last scan finished at ${new Date(time).toLocaleString()}`}
      data-refreshed-at={at}
    >
      Refreshed {timeAgo(at ?? '', now)}
    </span>
  )
}

export default function RoutingMemoryPage() {
  const [params, setParams] = useSearchParams()
  const reduced = useReducedMotion() ?? false
  const view = readView(params.get('view'))
  const sample = params.get('sample') === '1'
  const harness = params.get('harness') ?? ''
  const minTurns = Number(params.get('min_turns') ?? '') || 0
  const range = readSessionWindow(params.get('range'))
  // Sessions and the fleet read the window's records only; the minute is kept
  // until a refresh, so a page load's reads share the Router's scan.
  const [minute, setMinute] = useState(currentMinute)
  const since = sessionWindowSince(range, minute)
  const update = (changes: Record<string, string | null>) =>
    setParams(
      (current) => {
        const next = new URLSearchParams(current)
        for (const [key, value] of Object.entries(changes)) {
          if (value === null || value === '') next.delete(key)
          else next.set(key, value)
        }
        return next
      },
      { replace: true },
    )

  const list = useRoutingMemoryResource<SessionListResponse>(
    view === 'session' && !sample ? sessionsUrl({ harness, minTurns, since }) : null,
    'routing-memory sessions',
    view === 'session' && sample ? SAMPLE_LIST : null,
  )
  const fleet = useRoutingMemoryResource<FleetView>(
    view === 'fleet' && !sample ? fleetUrl('harness', since) : null,
    'the fleet view',
    view === 'fleet' && sample ? SAMPLE_FLEET : null,
  )
  // The harnesses to filter by come from the whole window's fleet groups, not the first page of sessions.
  // Every routing-memory read scans the whole window, so the harness options wait until the list and
  // the session shown have settled rather than competing with them.
  const [settledSession, setSettledSession] = useState<string | null>(null)
  const [detailRefresh, setDetailRefresh] = useState(0)
  const shownSession = params.get('session') ?? list.data?.sessions[0]?.session_ref ?? null
  const readyForGroups = !!list.data && (shownSession === null || settledSession === shownSession)
  const groups = useRoutingMemoryResource<FleetView>(
    view === 'session' && !sample && readyForGroups ? fleetUrl('harness', since) : null,
    'the harnesses',
    view === 'session' && sample ? SAMPLE_FLEET : null,
  )
  // Further pages of sessions, kept only while the first page they follow is the one shown.
  const [extra, setExtra] = useState<{
    after: SessionListResponse | null
    sessions: SessionSummary[]
    cursor: string | null
    loading: boolean
    error: string | null
  }>({ after: null, sessions: [], cursor: null, loading: false, error: null })
  const more =
    extra.after === list.data
      ? extra
      : { sessions: [], cursor: list.data?.next_cursor ?? null, loading: false, error: null }
  const loadMore = () => {
    if (!more.cursor || more.loading) return
    const after = list.data ?? null
    const cursor = more.cursor
    const sofar = more.sessions
    setExtra({ after, sessions: sofar, cursor, loading: true, error: null })
    fetchRoutingMemory<SessionListResponse>(
      sessionsUrl({ harness, minTurns, cursor, since }),
      'more sessions',
    ).then(
      (page) =>
        setExtra((current) =>
          current.after === after
            ? {
                after,
                sessions: [...sofar, ...page.sessions],
                cursor: page.next_cursor ?? null,
                loading: false,
                error: null,
              }
            : current,
        ),
      (error: unknown) =>
        setExtra((current) =>
          current.after === after
            ? {
                ...current,
                loading: false,
                error: error instanceof Error ? error.message : String(error),
              }
            : current,
        ),
    )
  }
  const active = view === 'session' ? list : fleet
  const refresh = () => {
    setMinute(currentMinute())
    active.refresh()
    if (view === 'session') setDetailRefresh((value) => value + 1)
  }
  const unavailable = active.error instanceof RoutingMemoryError && active.error.unavailable
  const sessions = [...(list.data?.sessions ?? []), ...more.sessions]
  const harnesses = harnessOptions(harness, groups.data, sessions)
  const selected = params.get('session') ?? sessions[0]?.session_ref ?? null
  const filters = (
    <div className="flex flex-wrap items-center gap-3">
      <Segmented
        aria-label="Harness"
        size="sm"
        value={harness || 'all'}
        onValueChange={(value) =>
          update({ harness: value === 'all' ? null : value, session: null })
        }
        options={[
          { value: 'all', label: 'All harnesses' },
          ...harnesses.map((name) => ({
            value: name,
            label: harnessName(name),
            icon: <HarnessMark harness={name} size={14} />,
          })),
        ]}
      />
      <Segmented
        aria-label="Minimum turns"
        size="sm"
        value={String(minTurns || 1)}
        onValueChange={(value) =>
          update({ min_turns: value === '1' ? null : value, session: null })
        }
        options={['1', '5', '20'].map((value) => ({
          value,
          label: value === '1' ? 'Any length' : `${value}+ turns`,
        }))}
      />
    </div>
  )

  let body
  if (unavailable) {
    body = <Unavailable onSample={() => update({ sample: '1' })} />
  } else if (active.error) {
    body = (
      <div role="alert">
        <Alert
          tone="danger"
          title="Routing memory could not load"
          actions={
            <Button variant="outline" size="sm" onClick={active.refresh}>
              Try again
            </Button>
          }
        >
          {active.error.message}
        </Alert>
      </div>
    )
  } else if (view === 'fleet') {
    body = fleet.data ? <RoutingMemoryFleet fleet={fleet.data} /> : <FleetSkeleton />
  } else if (!list.data) {
    body = <ListSkeleton />
  } else if (sessions.length === 0) {
    body = (
      <div className="flex flex-col gap-4">
        {harness || minTurns ? filters : null}
        <EmptyState
          icon={Waypoints}
          title="No sessions with routing memory"
          description={
            harness || minTurns
              ? `No session ${SESSION_WINDOW_TEXT[range]} matches these filters.`
              : `No session has routing decisions ${SESSION_WINDOW_TEXT[range]}. Older ones are under a longer window.`
          }
        />
      </div>
    )
  } else {
    body = (
      <div className="flex flex-col gap-4">
        {filters}
        <SessionList
          sessions={sessions}
          selected={selected}
          onSelect={(ref) => update({ session: ref })}
          more={{
            available: !!more.cursor,
            loading: more.loading,
            error: more.error,
            load: loadMore,
          }}
        />
        {selected ? (
          <SessionDetail
            key={selected}
            sessionRef={selected}
            sample={sample}
            refreshKey={detailRefresh}
            onSettled={setSettledSession}
          />
        ) : null}
      </div>
    )
  }

  return (
    <ModelProvidersProvider sample={sample ? SAMPLE_MODEL_PROVIDERS : null}>
      <PageContainer width="wide">
        <div data-motion={reduced ? 'reduced' : 'full'}>
          <PageHeader
            icon={<IconTile icon={Waypoints} tone="violet" size="lg" />}
            title="Memory"
            description="How each session's memory shapes its routing: task segments, feedback, cache and the decision at every turn. Labels and numbers only, never conversation text."
            meta={sample ? <Badge tone="warning">Sample data</Badge> : null}
            actions={
              <>
                {sample ? null : (
                  <>
                    <RefreshedStamp at={active.data?.refreshed_at} />
                    <Segmented
                      aria-label="Time window"
                      value={range}
                      onValueChange={(value) => {
                        setMinute(currentMinute())
                        update({
                          range: value === DEFAULT_SESSION_WINDOW ? null : value,
                          session: null,
                        })
                      }}
                      options={SESSION_WINDOWS}
                    />
                  </>
                )}
                <Segmented
                  aria-label="View"
                  value={view}
                  onValueChange={(value) => update({ view: value === 'session' ? null : value })}
                  options={[
                    {
                      value: 'session',
                      label: 'Sessions',
                      icon: <Rows3 aria-hidden="true" className="size-3.5" />,
                    },
                    {
                      value: 'fleet',
                      label: 'Fleet',
                      icon: <LayoutDashboard aria-hidden="true" className="size-3.5" />,
                    },
                  ]}
                />
                {sample ? (
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    onClick={() => update({ sample: null, session: null })}
                  >
                    Leave sample
                  </Button>
                ) : (
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={refresh}
                    disabled={active.loading}
                  >
                    <RefreshCw
                      aria-hidden="true"
                      className={cn(active.loading && 'animate-spin')}
                    />
                    Refresh
                  </Button>
                )}
              </>
            }
          />
          {sample ? (
            <Alert tone="warning" title="Sample data" className="mb-4">
              A synthetic session and fleet that follow the routing-memory contract, for previewing
              this page. Nothing here comes from this Router.
            </Alert>
          ) : null}
          <div key={view} className={ENTRANCE}>
            {body}
          </div>
        </div>
      </PageContainer>
    </ModelProvidersProvider>
  )
}
