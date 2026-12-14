import { useEffect, useState } from 'react'
import type { SystemStatus } from '../utils/routerRuntime'
import { fetchDashboardJson } from './dashboardPageRequests'

/**
 * Where the Router stands after setup activation, read from `/api/status`.
 *
 * Activation only saves the config and records it for `vllm-sr serve`; the
 * Router comes up later, or not at all when serve has exited. The wizard
 * claims the router is live only once the status reports routing access.
 */
export type SetupRouterReadinessState =
  | 'checking'
  | 'starting'
  | 'syncing'
  | 'ready'
  | 'stopped'
  | 'superseded'

export interface SetupRouterReadiness {
  state: SetupRouterReadinessState
  /** What the status reports about a Router that is not ready yet. */
  detail?: string
}

/** The Router's view of the document an activation saved. */
export interface SetupConfigActivation {
  activation_status?: string
  generated_runtime_hash?: string
  active_runtime_hash?: string
  activation?: {
    status?: string
    error?: string
  }
}

export const SETUP_CONFIG_SYNC_DETAIL =
  'Saved to the ConfigMap. The Router keeps serving the previous configuration until the kubelet sync lands; this page updates on its own.'

export const SETUP_CONFIG_SUPERSEDED_DETAIL =
  'A later save replaced this setup before the Router activated it. This page no longer tracks that saved configuration.'

export const SETUP_READINESS_POLL_MS = 2_000

const STOPPED_SERVICES = new Set(['Router', 'Envoy'])

export function describeSetupRouterReadiness(
  status: SystemStatus | null,
  activation?: SetupConfigActivation | null,
  expectedHash?: string | null,
): SetupRouterReadiness {
  if (expectedHash) {
    // A Router that already answered /api/status is not proof that it serves
    // the document this activation saved. Wait for the exact saved hash.
    // active_runtime_hash is what the Router serves now, while
    // generated_runtime_hash is only what the ConfigMap holds: a later save
    // can be pending or rejected without replacing the serving document.
    const servingSaved = activation?.active_runtime_hash === expectedHash
    if (!servingSaved) {
      // The activation status and its error describe whatever document the
      // ConfigMap holds now, so a different generated hash means a later save
      // replaced this one and this page must stop waiting: it would otherwise
      // stay in sync forever when that save activates, or show that save's
      // rejection as if this setup had failed.
      if (
        activation?.generated_runtime_hash &&
        activation.generated_runtime_hash !== expectedHash
      ) {
        return { state: 'superseded', detail: SETUP_CONFIG_SUPERSEDED_DETAIL }
      }
      const active =
        activation?.activation_status === 'active' &&
        activation.generated_runtime_hash === expectedHash &&
        activation.active_runtime_hash === expectedHash
      if (!active) {
        if (
          activation?.activation_status === 'failed' ||
          activation?.activation?.status === 'failed' ||
          activation?.activation?.status === 'rejected'
        ) {
          return {
            state: 'stopped',
            detail:
              activation?.activation?.error || 'The Router rejected the saved configuration.',
          }
        }
        return { state: 'syncing', detail: SETUP_CONFIG_SYNC_DETAIL }
      }
    }
  }
  if (!status) return { state: 'checking' }
  const services = status.services ?? []
  const routingAccess = services.find((service) => service.component === 'gateway')
  if (routingAccess ? routingAccess.healthy : status.overall === 'healthy') {
    return { state: 'ready' }
  }

  const stopped = services.find(
    (service) => STOPPED_SERVICES.has(service.name) && service.status === 'not running',
  )
  if (stopped) {
    return { state: 'stopped', detail: stopped.message || `${stopped.name} is not running` }
  }

  const router = services.find((service) => service.name === 'Router')
  return { state: 'starting', detail: status.router_runtime?.message || router?.message }
}

/**
 * Polls `/api/status` while enabled and stops once the Router is ready. A
 * stopped Router keeps being polled, so a fixed `vllm-sr serve` still turns
 * the page live. When an activation saved a live-reload document, its exact
 * hash must also become active: an already-healthy Router is still serving
 * the previous config until the kubelet sync lands. Once this setup's hash is
 * the active one it counts as ready even if a later save is pending or
 * rejected; a later save that replaces the document before this setup ever
 * activated ends the wait as superseded, a terminal state.
 */
export function useSetupRouterReadiness(
  enabled: boolean,
  expectedHash?: string | null,
  fetcher: typeof fetch = fetch,
): SetupRouterReadiness {
  const [readiness, setReadiness] = useState<SetupRouterReadiness>({ state: 'checking' })

  useEffect(() => {
    if (!enabled) return
    let cancelled = false
    let timer: number | undefined
    const poll = async () => {
      let status: SystemStatus | null = null
      let activation: SetupConfigActivation | null = null
      try {
        status = await fetchDashboardJson<SystemStatus>('/api/status', 'System status', fetcher)
      } catch {
        status = null
      }
      if (expectedHash) {
        try {
          activation = await fetchDashboardJson<SetupConfigActivation>(
            '/api/router/api/v1/config/hash',
            'Router config hash',
            fetcher,
          )
        } catch {
          activation = null
        }
      }
      if (cancelled) return
      const next = describeSetupRouterReadiness(status, activation, expectedHash)
      setReadiness(next)
      if (next.state !== 'ready' && next.state !== 'superseded')
        timer = window.setTimeout(() => void poll(), SETUP_READINESS_POLL_MS)
    }
    void poll()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [enabled, expectedHash, fetcher])

  return readiness
}
