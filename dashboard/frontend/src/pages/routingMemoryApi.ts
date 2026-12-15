import { useCallback, useEffect, useState } from 'react'

import type { FleetView, SessionListResponse, SessionView } from './routingMemoryTypes'
import type { SessionWindow } from './sessionWindows'

export const ROUTING_MEMORY_API = '/api/router/api/v1/observability/routing-memory'

export class RoutingMemoryError extends Error {
  readonly status: number

  constructor(label: string, status: number, statusText: string) {
    super(`Could not load ${label}: ${status} ${statusText}`.trim())
    this.name = 'RoutingMemoryError'
    this.status = status
  }

  /** The Router (or the Dashboard's gateway) does not serve the routing-memory API. */
  get unavailable(): boolean {
    return this.status === 404 || this.status === 501
  }
}

export interface SessionFilters {
  harness?: string
  minTurns?: number
  limit?: number
  cursor?: string
  /** Only sessions with records in this window; the Router keeps one refreshed scan per window. */
  since?: SessionWindow
}

export function sessionsUrl(filters: SessionFilters = {}): string {
  const query = new URLSearchParams()
  if (filters.since) query.set('since', filters.since)
  if (filters.harness) query.set('harness', filters.harness)
  if (filters.minTurns && filters.minTurns > 1) query.set('min_turns', String(filters.minTurns))
  query.set('sort', 'last_at')
  query.set('limit', String(filters.limit ?? 50))
  if (filters.cursor) query.set('cursor', filters.cursor)
  return `${ROUTING_MEMORY_API}/sessions?${query.toString()}`
}

/** One session with all of its turns; the Router finds it among the window's sessions. */
export function sessionUrl(sessionRef: string, since?: SessionWindow): string {
  const path = `${ROUTING_MEMORY_API}/sessions/${encodeURIComponent(sessionRef)}`
  return since ? `${path}?${new URLSearchParams({ since })}` : path
}

export function fleetUrl(groupBy: 'harness' | 'recipe' = 'harness', since?: SessionWindow): string {
  const query = new URLSearchParams({ group_by: groupBy })
  if (since) query.set('since', since)
  return `${ROUTING_MEMORY_API}/fleet?${query.toString()}`
}

// A window's first read answers 503 while the Router's first scan of it runs,
// which can take as long as the Replay read timeout.
const WARMING_RETRY_MS = 3_000
const WARMING_RETRIES = 10

function wait(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason)
    const timer = setTimeout(resolve, ms)
    signal?.addEventListener(
      'abort',
      () => {
        clearTimeout(timer)
        reject(signal.reason)
      },
      { once: true },
    )
  })
}

export async function fetchRoutingMemory<T>(
  url: string,
  label: string,
  signal?: AbortSignal,
): Promise<T> {
  for (let attempt = 0; ; attempt += 1) {
    const response = await fetch(url, { signal, headers: { Accept: 'application/json' } })
    if (response.status === 503 && attempt < WARMING_RETRIES) {
      await wait(WARMING_RETRY_MS, signal)
      continue
    }
    if (!response.ok) throw new RoutingMemoryError(label, response.status, response.statusText)
    return (await response.json()) as T
  }
}

export interface Resource<T> {
  data: T | null
  error: RoutingMemoryError | Error | null
  loading: boolean
  refresh: () => void
}

/**
 * Loads one routing-memory resource. With `sample` set it answers with the
 * synthetic data instead of calling the Router; with `url` null it loads nothing.
 */
export function useRoutingMemoryResource<T>(
  url: string | null,
  label: string,
  sample: (() => T) | null,
): Resource<T> {
  const [state, setState] = useState<{ data: T | null; error: Error | null; loading: boolean }>(
    () => ({ data: sample ? sample() : null, error: null, loading: !sample && url !== null }),
  )
  const [tick, setTick] = useState(0)
  const refresh = useCallback(() => setTick((value) => value + 1), [])

  useEffect(() => {
    if (sample) {
      setState({ data: sample(), error: null, loading: false })
      return
    }
    if (url === null) {
      setState({ data: null, error: null, loading: false })
      return
    }
    const controller = new AbortController()
    setState((current) => ({ ...current, loading: true }))
    fetchRoutingMemory<T>(url, label, controller.signal).then(
      (data) => setState({ data, error: null, loading: false }),
      (error: unknown) => {
        if (controller.signal.aborted) return
        setState({
          data: null,
          error: error instanceof Error ? error : new Error(String(error)),
          loading: false,
        })
      },
    )
    return () => controller.abort()
  }, [url, label, sample, tick])

  return { ...state, refresh }
}

export type { FleetView, SessionListResponse, SessionView }
