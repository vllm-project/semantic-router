import { MiniStat } from '../ui'
import { endpointHost } from './systemOneDeploymentPresentation'
import { formatLatency, formatRate, type ExternalDecisionHealth } from './useDecisionObservations'

/**
 * What is true of an external decision API: where it answers, and what its
 * recent decision calls show. It has no replicas, device or engine the
 * Dashboard could report.
 */
export default function DecisionExternalStats({
  endpoint,
  health,
  loading,
}: {
  endpoint?: string
  health: ExternalDecisionHealth | null
  loading?: boolean
}) {
  const pending = <span className="text-muted-foreground">{loading ? '…' : '—'}</span>
  return (
    <>
      <MiniStat
        label="Endpoint"
        value={
          <span className="block truncate font-mono text-base" title={endpoint}>
            {endpointHost(endpoint) || '—'}
          </span>
        }
        hint="external decision API"
      />
      <MiniStat
        label="Answered"
        value={health?.requests ? formatRate(health.successRate) : pending}
        hint={
          health
            ? health.requests
              ? `of ${health.requests.toLocaleString()} recent requests`
              : 'no recent decision calls'
            : 'from Router Replay'
        }
      />
      <MiniStat
        label="Latency"
        value={health?.p50 !== undefined ? `p50 ${formatLatency(health.p50)}` : pending}
        hint={
          health?.p95 !== undefined
            ? `p95 ${formatLatency(health.p95)}`
            : health?.latencyNote
              ? 'needs the Router metrics'
              : 'from the Router metrics'
        }
      />
      <MiniStat
        label="Timeouts"
        value={health ? health.timedOut.toLocaleString() : pending}
        hint="recent requests"
      />
    </>
  )
}
