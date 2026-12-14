import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { insightsUnavailableReason, type InsightsUnavailableReason } from './insightsPageApi'
import { fetchAbortableInsightsJSON, isAbortError } from './insightsPageRequestSupport'
import type { RunCall } from './insightsRunTypes'
import type { ReplayFallbackExecution, ReplayRecord } from './insightsSessionReplayTypes'

const REPLAYS = '/api/router/api/v1/observability/replays'
/** The list API's largest page. */
export const RECORD_PAGE = 100

type Json = Record<string, unknown>

const isObject = (value: unknown): value is Json =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

function pick(source: unknown, keys: readonly string[]): Json | undefined {
  if (!isObject(source)) return undefined
  const out: Json = {}
  for (const key of keys) if (source[key] !== undefined) out[key] = source[key]
  return out
}

const RECORD_FIELDS = [
  'id',
  'timestamp',
  'request_id',
  'session_id',
  'conversation_id',
  'thread_id',
  'turn_index',
  'recipe',
  'decision',
  'decision_tier',
  'decision_priority',
  'original_model',
  'selected_model',
  'reasoning_effort',
  'reasoning_effort_source',
  'ladder_move',
  'selection_method',
  'confidence_score',
  'confidence_score_available',
  'signals',
  'signal_values',
  'signal_confidences',
  'response_status',
  'lifecycle_state',
  'ended_at',
  'duration_ms',
  'terminal_reason',
  'from_cache',
  'streaming',
  'prompt_tokens',
  'completion_tokens',
  'cached_prompt_tokens',
  'cache_write_tokens',
  'total_tokens',
  'actual_cost',
  'currency',
  'provider_cache',
] as const

const DIAGNOSTIC_FIELDS = [
  'previous_model',
  'proposal_model',
  'selected_model',
  'session_action',
  'session_phase',
  'session_reason',
  'hard_lock_reason',
  'decision_reason',
  'signal_errors',
  'decision_ranking',
  'memory_backend',
  'memory_status',
  'memory_fail_open',
  'stage_timings',
  'skipped_questions',
] as const

const POLICY_FIELDS = [
  'identity',
  'mode',
  'action',
  'phase',
  'current_model',
  'base_selected_model',
  'selected_model',
  'final_model',
  'active_tool_loop',
  'hard_locked',
  'memory_turn_count',
  'switch_count',
  'idle_known',
  'idle_for_seconds',
  'idle_expired',
  'cache_warmth',
  'switch_margin',
  'candidate_models',
  'final_scores',
  'switch_gate',
  'utility',
  'failover',
] as const

const ATTEMPT_FIELDS = [
  'ordinal',
  'model',
  'backend',
  'publisher',
  'status_code',
  'trigger_class',
  'retryable',
  'duration_ns',
  'prompt_tokens',
  'completion_tokens',
  'discarded',
  'context_length_exceeded',
  'escalation_failure',
] as const

/** A fallback audit with its attempts' labels and numbers only: no provider reply text. */
function leanExecution(raw: unknown): string | undefined {
  if (typeof raw !== 'string') return undefined
  try {
    const parsed = JSON.parse(raw) as Json
    if (!Array.isArray(parsed.attempts)) return undefined
    const execution: ReplayFallbackExecution = {
      initial_model: typeof parsed.initial_model === 'string' ? parsed.initial_model : undefined,
      selected_model: typeof parsed.selected_model === 'string' ? parsed.selected_model : undefined,
      final_status: typeof parsed.final_status === 'string' ? parsed.final_status : undefined,
      total_duration_ns:
        typeof parsed.total_duration_ns === 'number' ? parsed.total_duration_ns : undefined,
      attempts: parsed.attempts.map(
        (attempt) =>
          pick(attempt, ATTEMPT_FIELDS) as unknown as ReplayFallbackExecution['attempts'][number],
      ),
      skipped: Array.isArray(parsed.skipped)
        ? parsed.skipped.map(
            (one) => pick(one, ['model', 'reason']) as { model: string; reason: string },
          )
        : undefined,
    }
    return JSON.stringify(execution)
  } catch {
    return undefined
  }
}

/**
 * A record kept to the fields the replay reads. The list API's lean form
 * already leaves prompts, bodies and tool payloads out; this also drops the
 * session's name, tool traces, reviews, outcome reasons and provider replies,
 * so no text a person or a model wrote can reach the replay.
 */
export function leanReplayRecord(raw: unknown): ReplayRecord | undefined {
  const record = pick(raw, RECORD_FIELDS)
  if (!record || typeof record.id !== 'string' || typeof record.timestamp !== 'string')
    return undefined
  const source = raw as Json
  const diagnostics = pick(source.route_diagnostics, DIAGNOSTIC_FIELDS)
  if (diagnostics) record.route_diagnostics = diagnostics
  const policy = pick(source.session_policy, POLICY_FIELDS)
  if (policy) record.session_policy = policy
  const protection = pick(isObject(source.learning) ? source.learning.protection : undefined, [
    'phase',
    'memory_turn_count',
    'switch_count',
  ])
  if (protection) record.learning = { protection }
  const accounting = pick(source.cost_accounting, ['pricing_source', 'router_calls'])
  if (accounting) {
    if (Array.isArray(accounting.router_calls)) {
      accounting.router_calls = accounting.router_calls.map((call) =>
        pick(call, ['kind', 'model', 'calls', 'cost', 'currency']),
      )
    }
    record.cost_accounting = accounting
  }
  const agent = pick(source.agent, ['harness', 'id', 'parent_id', 'kind', 'type', 'request_class'])
  if (agent) record.agent = agent
  if (Array.isArray(source.outcomes)) {
    const fallbacks = source.outcomes.flatMap((outcome) => {
      if (!isObject(outcome) || outcome.source !== 'fallback') return []
      const raw = isObject(outcome.metadata) ? outcome.metadata : {}
      const metadata: Record<string, string> = {}
      const execution = leanExecution(raw.execution_record)
      if (execution) metadata.execution_record = execution
      // the failover anchor's model names and the retry flag; never a reason or a reply
      for (const key of [
        'retry_same_model',
        'anchor_model',
        'anchor_effort',
        'served_by_fallback',
      ]) {
        if (typeof raw[key] === 'string') metadata[key] = raw[key]
      }
      return [
        {
          source: 'fallback',
          target: 'request',
          verdict: typeof outcome.verdict === 'string' ? outcome.verdict : '',
          metadata: Object.keys(metadata).length ? metadata : undefined,
        },
      ]
    })
    if (fallbacks.length) record.outcomes = fallbacks
  }
  return record as unknown as ReplayRecord
}

/** Every record of a run, calls and their Looper hops, oldest first as the run API orders them. */
export function runRecordOrder(calls: RunCall[]): string[] {
  const all: { id: string; at: number }[] = []
  const add = (call: RunCall) => {
    all.push({ id: call.record_id, at: Date.parse(call.timestamp) })
    for (const hop of call.hops ?? []) add(hop)
  }
  for (const call of calls) add(call)
  all.sort(
    (left, right) => left.at - right.at || (left.id < right.id ? -1 : left.id > right.id ? 1 : 0),
  )
  return all.map((entry) => entry.id)
}

/** The list page, newest first, that holds the record at `ascending` of `total`. */
export function pageOffsetFor(ascending: number, total: number): number {
  const newestFirst = Math.max(0, total - 1 - ascending)
  return Math.floor(newestFirst / RECORD_PAGE) * RECORD_PAGE
}

interface ListPage {
  total?: number
  count: number
  data?: unknown[]
}

export interface ReplayRecords {
  records: ReadonlyMap<string, ReplayRecord>
  /** Record ids the list could not find, such as records that expired. */
  missing: ReadonlySet<string>
  loading: boolean
  error?: string
  unavailable?: InsightsUnavailableReason
  /** Loads the pages that hold these records, if they are not loaded yet. */
  ensure: (ids: string[]) => void
}

/**
 * The session's records in their lean list form, read a page at a time as the
 * replay needs them: the list holds the session's newest record first, so the
 * page of a record follows from its place in the run.
 */
export function useReplayRecords(sessionId: string, calls: RunCall[]): ReplayRecords {
  const order = useMemo(() => runRecordOrder(calls), [calls])
  const position = useMemo(() => new Map(order.map((id, index) => [id, index])), [order])
  const [state, setState] = useState<{
    session: string
    records: Map<string, ReplayRecord>
    missing: Set<string>
    pending: number
    error?: string
    unavailable?: InsightsUnavailableReason
  }>(() => ({ session: sessionId, records: new Map(), missing: new Set(), pending: 0 }))
  const pages = useRef(new Map<number, Promise<ListPage | undefined>>())
  const total = useRef<number | undefined>(undefined)
  const abort = useRef<AbortController | undefined>(undefined)

  useEffect(() => {
    const controller = new AbortController()
    abort.current = controller
    pages.current = new Map()
    total.current = undefined
    setState({ session: sessionId, records: new Map(), missing: new Set(), pending: 0 })
    return () => controller.abort()
  }, [sessionId])

  const loadPage = useCallback(
    (offset: number): Promise<ListPage | undefined> => {
      const known = pages.current.get(offset)
      if (known) return known
      const controller = abort.current
      if (!controller || !sessionId) return Promise.resolve(undefined)
      const query = new URLSearchParams({
        session_id: sessionId,
        limit: String(RECORD_PAGE),
        offset: String(offset),
        showDetails: 'false',
      })
      setState((current) => ({ ...current, pending: current.pending + 1 }))
      const read = fetchAbortableInsightsJSON<ListPage>(
        `${REPLAYS}?${query.toString()}`,
        'session records',
        controller.signal,
      )
        .then((page) => {
          if (typeof page.total === 'number') total.current = page.total
          const lean = (page.data ?? []).flatMap((raw) => {
            const record = leanReplayRecord(raw)
            return record ? [record] : []
          })
          setState((current) => {
            if (current.session !== sessionId) return current
            const records = new Map(current.records)
            for (const record of lean) records.set(record.id, record)
            return { ...current, records, pending: current.pending - 1, error: undefined }
          })
          return page
        })
        .catch((error: unknown) => {
          pages.current.delete(offset)
          if (isAbortError(error)) return undefined
          setState((current) =>
            current.session !== sessionId
              ? current
              : {
                  ...current,
                  pending: current.pending - 1,
                  error: error instanceof Error ? error.message : 'Unknown error',
                  unavailable: insightsUnavailableReason(error),
                },
          )
          return undefined
        })
      pages.current.set(offset, read)
      return read
    },
    [sessionId],
  )

  const records = state.records
  const ensure = useCallback(
    (ids: string[]) => {
      for (const id of ids) {
        if (records.has(id) || state.missing.has(id)) continue
        const at = position.get(id)
        if (at === undefined) continue
        const offset = pageOffsetFor(at, total.current ?? order.length)
        void loadPage(offset).then(async (page) => {
          if (!page || page.data?.some((raw) => (raw as Json)?.id === id)) return
          // The list moved since the run was read: look one page either side.
          const before = await loadPage(Math.max(0, offset - RECORD_PAGE))
          const after = await loadPage(offset + RECORD_PAGE)
          const found = [before, after].some((one) =>
            one?.data?.some((raw) => (raw as Json)?.id === id),
          )
          if (!found) {
            setState((current) =>
              current.session !== sessionId
                ? current
                : { ...current, missing: new Set(current.missing).add(id) },
            )
          }
        })
      }
    },
    [loadPage, order.length, position, records, sessionId, state.missing],
  )

  const current = state.session === sessionId
  return {
    records: current ? state.records : new Map(),
    missing: current ? state.missing : new Set(),
    loading: current && state.pending > 0,
    error: current ? state.error : undefined,
    unavailable: current ? state.unavailable : undefined,
    ensure,
  }
}
