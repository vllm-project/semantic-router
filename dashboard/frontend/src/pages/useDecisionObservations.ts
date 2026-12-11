import { useDashboardObservation } from '../utils/useDashboardObservation'

/**
 * The decision calls of the Router's recent replay records: how many requests
 * asked the decision model, how many had a question fail or time out, and the
 * answers it gave. Latency comes from the Router's metrics when the Dashboard
 * reaches them; replay records do not time the calls.
 */
export interface DecisionObservations {
  records: number
  since?: string
  until?: string
  requests: number
  failed: number
  timed_out: number
  /** Per model a decision call named: its requests, and of those the ones that failed or timed out. */
  models: Array<{
    model: string
    calls: number
    requests: number
    failed?: number
    timed_out?: number
  }>
  questions: Array<{
    question: string
    errors: number
    timeouts: number
    reasons: Record<string, number>
  }>
  answers: Array<{ question: string; answer: string; count: number }>
  latency: Array<{
    deployment: string
    calls: number
    timeouts: number
    failures: number
    p50_ms?: number
    p95_ms?: number
  }>
  latency_unavailable?: string
  replay_unavailable?: string
}

export function isDecisionObservations(value: unknown): value is DecisionObservations {
  if (!value || typeof value !== 'object') return false
  const body = value as DecisionObservations
  return (
    Number.isFinite(body.records) &&
    Number.isFinite(body.requests) &&
    Number.isFinite(body.failed) &&
    Number.isFinite(body.timed_out) &&
    Array.isArray(body.models) &&
    Array.isArray(body.questions) &&
    Array.isArray(body.answers) &&
    Array.isArray(body.latency)
  )
}

export function useDecisionObservations(enabled = true) {
  const observation = useDashboardObservation<DecisionObservations>(
    '/api/decision-model/observations',
    { enabled, pollMs: 60_000, timeoutMs: 20_000 },
  )
  const invalid = observation.data !== null && !isDecisionObservations(observation.data)
  return {
    ...observation,
    data: invalid ? null : observation.data,
    error: invalid ? 'Decision observations returned an invalid response.' : observation.error,
  }
}

/** What the recent decision calls say about an external decision API. */
export interface ExternalDecisionHealth {
  requests: number
  /** Requests whose questions all answered. */
  answered: number
  timedOut: number
  successRate: number | null
  p50?: number
  p95?: number
  /** Why latency is missing, when it is. */
  latencyNote?: string
}

/**
 * One deployment's health from its own calls: the replay counts of the model
 * it serves, never another deployment's.
 */
export function externalDecisionHealth(
  observations: DecisionObservations | null | undefined,
  deployment: string,
  model?: string,
): ExternalDecisionHealth | null {
  if (!observations) return null
  const latency = observations.latency.find((entry) => entry.deployment === deployment)
  // Replay names a deployment's System One calls by its served model or by the
  // deployment itself, depending on the deployment: count both.
  const names = new Set([deployment, model].filter(Boolean))
  const calls = observations.models.filter((entry) => names.has(entry.model))
  const sum = (pick: (entry: (typeof calls)[number]) => number) =>
    calls.reduce((total, entry) => total + pick(entry), 0)
  const requests = sum((entry) => entry.requests ?? 0)
  const answered = Math.max(0, requests - sum((entry) => entry.failed ?? 0))
  return {
    requests,
    answered,
    timedOut: sum((entry) => entry.timed_out ?? 0),
    successRate: requests ? answered / requests : null,
    p50: latency?.p50_ms,
    p95: latency?.p95_ms,
    latencyNote:
      latency?.p50_ms !== undefined
        ? undefined
        : observations.latency_unavailable || 'The Router reports no latency for it yet',
  }
}

export function formatLatency(milliseconds: number | undefined): string {
  if (milliseconds === undefined || !Number.isFinite(milliseconds)) return '—'
  return milliseconds < 1000
    ? `${Math.round(milliseconds)} ms`
    : `${(milliseconds / 1000).toFixed(milliseconds < 10_000 ? 2 : 1)} s`
}

export function formatRate(rate: number | null): string {
  if (rate === null) return '—'
  return `${Math.round(rate * 1000) / 10}%`
}
