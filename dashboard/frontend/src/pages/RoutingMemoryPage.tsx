import { useEffect, useMemo, useRef, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { RefreshCw, Waypoints } from 'lucide-react'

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
  StatCard,
  cn,
} from '../ui'
import RoutingMemoryAnatomy from './RoutingMemoryAnatomy'
import RoutingMemoryFleet from './RoutingMemoryFleet'
import { SegmentGraph, TransitionSankey } from './RoutingMemoryGraph'
import RoutingMemoryTimeline from './RoutingMemoryTimeline'
import {
  RoutingMemoryError,
  fetchRoutingMemory,
  fleetUrl,
  sessionUrl,
  sessionsUrl,
  useRoutingMemoryResource,
} from './routingMemoryApi'
import {
  deltaLabel,
  formatTokens,
  formatUsd,
  harnessLabel,
  harnessOptions,
  initialTurn,
  modelColorsOf,
} from './routingMemoryLayout'
import { sampleFleet, sampleSession, sampleSessions } from './routingMemorySample'
import type {
  FleetView,
  SessionListResponse,
  SessionSummary,
  SessionView,
} from './routingMemoryTypes'

const SAMPLE_LIST = (): SessionListResponse => ({ sessions: sampleSessions(), next_cursor: null })
const SAMPLE_VIEW = (): SessionView => sampleSession()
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

function CostComparison({ summary }: { summary: SessionSummary }) {
  const rows = [
    { label: 'Actual', value: summary.cost_usd.actual, color: '#0072B2' },
    { label: 'Always keep', value: summary.cost_usd.always_keep, color: '#999999' },
    { label: 'Always best', value: summary.cost_usd.always_best, color: '#E69F00' },
  ]
  const max = Math.max(...rows.map((row) => row.value), 1e-9)
  return (
    <Card className="gap-2 px-4 py-4">
      <span className="text-[13px] font-medium text-muted-foreground">
        Cost against counterfactuals
      </span>
      <div className="flex flex-col gap-1.5">
        {rows.map((row) => (
          <div
            key={row.label}
            className="grid grid-cols-[5.5rem_1fr_4.5rem] items-center gap-2 text-xs"
          >
            <span className="text-muted-foreground">{row.label}</span>
            <span className="h-2 overflow-hidden rounded-full bg-muted" aria-hidden="true">
              <span
                className="block h-full rounded-full"
                style={{ width: `${(row.value / max) * 100}%`, background: row.color }}
              />
            </span>
            <span className="text-right font-mono tabular-nums">{formatUsd(row.value)}</span>
          </div>
        ))}
      </div>
    </Card>
  )
}

function SummaryStrip({ summary }: { summary: SessionSummary }) {
  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
      <StatCard
        label="Turns"
        value={summary.turns}
        hint={`${harnessLabel(summary.harness)} · ${summary.recipe} · ${summary.requests.toLocaleString()} requests · ${summary.segments} ${summary.segments === 1 ? 'segment' : 'segments'}`}
      />
      <CostComparison summary={summary} />
      <StatCard
        label="Cache savings"
        value={summary.cache.savings_usd}
        format={formatUsd}
        hint={`${formatTokens(summary.cache.read_tokens)} read · ${formatTokens(summary.cache.write_tokens)} written`}
      />
      <StatCard
        label="Switches"
        value={summary.switches}
        hint={`${summary.escalations} escalations · ${summary.flaps} flaps · ${summary.fallbacks} fallback turns`}
      />
    </div>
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
  return (
    <Card className="gap-0 py-0">
      <div className="max-h-72 overflow-auto">
        <table className="w-full text-sm">
          <caption className="sr-only">Sessions with routing memory, newest first</caption>
          <thead className="sticky top-0 bg-card text-xs text-muted-foreground">
            <tr className="border-b border-border">
              <th scope="col" className="px-4 py-2 text-left font-medium">
                Session
              </th>
              <th scope="col" className="px-2 py-2 text-left font-medium">
                Harness
              </th>
              <th scope="col" className="px-2 py-2 text-right font-medium">
                Turns
              </th>
              <th scope="col" className="px-2 py-2 text-right font-medium">
                Cost
              </th>
              <th scope="col" className="px-2 py-2 text-right font-medium">
                vs best
              </th>
              <th scope="col" className="px-2 py-2 text-right font-medium">
                Switches
              </th>
              <th scope="col" className="px-4 py-2 text-right font-medium">
                Last turn
              </th>
            </tr>
          </thead>
          <tbody>
            {sessions.map((session) => {
              const active = session.session_ref === selected
              const delta = deltaLabel(session.cost_usd.actual, session.cost_usd.always_best)
              return (
                <tr
                  key={session.session_ref}
                  className={cn(
                    'cursor-pointer border-b border-border/60 last:border-0 hover:bg-accent/60',
                    active && 'bg-primary-soft/60',
                  )}
                  onClick={() => onSelect(session.session_ref)}
                  aria-selected={active}
                >
                  <td className="px-4 py-2">
                    <button
                      type="button"
                      className="inline-flex items-center gap-2 font-mono text-xs text-foreground outline-none focus-visible:underline"
                      onClick={(event) => {
                        event.stopPropagation()
                        onSelect(session.session_ref)
                      }}
                    >
                      {session.live ? (
                        <span
                          className="size-1.5 rounded-full bg-success"
                          title="Memory still held"
                        />
                      ) : (
                        <span className="size-1.5" />
                      )}
                      {session.session_ref}
                    </button>
                  </td>
                  <td
                    className={cn('px-2 py-2 text-xs', !session.harness && 'text-muted-foreground')}
                  >
                    {harnessLabel(session.harness)}
                  </td>
                  <td className="px-2 py-2 text-right font-mono text-xs tabular-nums">
                    {session.turns}
                  </td>
                  <td className="px-2 py-2 text-right font-mono text-xs tabular-nums">
                    {formatUsd(session.cost_usd.actual)}
                  </td>
                  <td
                    className={cn(
                      'px-2 py-2 text-right font-mono text-xs tabular-nums',
                      delta.tone === 'better' && 'text-success-foreground',
                      delta.tone === 'worse' && 'text-warning-foreground',
                      delta.tone === 'same' && 'text-muted-foreground',
                    )}
                  >
                    {delta.text}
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
          latest first
        </span>
        {more.error ? <span className="text-danger-foreground">{more.error}</span> : null}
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
  const resource = useRoutingMemoryResource<SessionView>(
    sample ? null : sessionUrl(sessionRef),
    'the session',
    sample ? SAMPLE_VIEW : null,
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

  if (resource.loading && !view) return <Skeleton className="h-[640px] rounded-xl" />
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
  const setTab = (value: SessionTab) =>
    setParams(
      (current) => {
        const next = new URLSearchParams(current)
        if (value === 'timeline') next.delete('tab')
        else next.set('tab', value)
        return next
      },
      { replace: true },
    )
  const turn = selected !== null ? view.turns[selected] : null
  return (
    <div className="flex flex-col gap-4">
      <SummaryStrip summary={view.summary} />
      <div className="flex items-center justify-between gap-3">
        <Segmented
          aria-label="Session view"
          value={tab}
          onValueChange={setTab}
          options={[
            { value: 'timeline', label: 'Timeline' },
            { value: 'graph', label: 'Graph' },
          ]}
        />
        <span className="text-xs text-muted-foreground">
          {view.summary.live ? 'Memory held now' : 'Memory expired; turns from Replay'} ·{' '}
          {new Date(view.summary.first_at).toLocaleString()} →{' '}
          {new Date(view.summary.last_at).toLocaleTimeString()}
        </span>
      </div>
      {tab === 'timeline' ? (
        <>
          <RoutingMemoryTimeline
            view={view}
            modelColors={modelColors}
            selected={selected}
            onSelect={setSelected}
          />
          {turn ? <RoutingMemoryAnatomy turn={turn} scope={view.summary.session_ref} /> : null}
        </>
      ) : (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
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

export default function RoutingMemoryPage() {
  const [params, setParams] = useSearchParams()
  const view = readView(params.get('view'))
  const sample = params.get('sample') === '1'
  const harness = params.get('harness') ?? ''
  const minTurns = Number(params.get('min_turns') ?? '') || 0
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
    view === 'session' && !sample ? sessionsUrl({ harness, minTurns }) : null,
    'routing-memory sessions',
    view === 'session' && sample ? SAMPLE_LIST : null,
  )
  const fleet = useRoutingMemoryResource<FleetView>(
    view === 'fleet' && !sample ? fleetUrl() : null,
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
    view === 'session' && !sample && readyForGroups ? fleetUrl() : null,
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
      sessionsUrl({ harness, minTurns, cursor }),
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
          ...harnesses.map((name) => ({ value: name, label: name })),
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
    body = fleet.data ? (
      <RoutingMemoryFleet fleet={fleet.data} />
    ) : (
      <Skeleton className="h-[560px] rounded-xl" />
    )
  } else if (!list.data) {
    body = <Skeleton className="h-[640px] rounded-xl" />
  } else if (sessions.length === 0) {
    body = (
      <div className="flex flex-col gap-4">
        {harness || minTurns ? filters : null}
        <EmptyState
          icon={Waypoints}
          title="No sessions with routing memory"
          description={
            harness || minTurns
              ? 'No session matches these filters.'
              : 'Sessions appear here once the Router records session routing decisions.'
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
    <PageContainer width="wide">
      <PageHeader
        icon={<IconTile icon={Waypoints} tone="violet" size="lg" />}
        title="Routing memory"
        description="How each session's memory shapes its routing: task segments, feedback, cache and the decision at every turn. Labels and numbers only, never conversation text."
        meta={sample ? <Badge tone="warning">Sample data</Badge> : null}
        actions={
          <>
            <Segmented
              aria-label="View"
              value={view}
              onValueChange={(value) => update({ view: value === 'session' ? null : value })}
              options={[
                { value: 'session', label: 'Sessions' },
                { value: 'fleet', label: 'Fleet' },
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
                <RefreshCw aria-hidden="true" className={cn(active.loading && 'animate-spin')} />
                Refresh
              </Button>
            )}
          </>
        }
      />
      {sample ? (
        <Alert tone="warning" title="Sample data">
          A synthetic session and fleet that follow the routing-memory contract, for previewing this
          page. Nothing here comes from this Router.
        </Alert>
      ) : null}
      {body}
    </PageContainer>
  )
}
