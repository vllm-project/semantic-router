import { systemOneDeploymentOption } from './systemOneDeploymentPresentation'

export interface SystemOneDeployment {
  id: string
  model: string
  ready: boolean
  question_types: string[]
  surfaces: string[]
  unavailable_reason?: string
  artifact?: string
  repo?: string
  family?: string
  /** Presets a remote systemone deployment declares, such as pii or halu. */
  presets?: string[]
  max_input_tokens?: number
  max_scan_tokens?: number
  /** An external decision API the config's model catalog declares; the Dashboard calls it itself. */
  external?: boolean
  endpoint?: string
  /** delegated: the API answers with the requesting user's credential. */
  auth?: 'delegated' | 'key' | 'none'
  schema?: string
  call_timeout_ms?: number
  /** The Dashboard reaches the external API through its local decision forward. */
  forwarded?: boolean
}
export interface SystemOneRoute {
  model: string
  recipe: string
  algorithms: string[]
  question_types: string[]
  execution_timeout_ms: number
}
export interface SystemOneRoutes {
  available: boolean
  routes: SystemOneRoute[]
}
export type SystemOneTarget = SystemOneDeployment & {
  key: string
} & (
    | { kind: 'route'; recipe: string; algorithms: string[]; execution_timeout_ms: number }
    | { kind: 'deployment'; timeout_ms: number }
  )

export function isSystemOneRoutes(value: unknown): value is SystemOneRoutes {
  if (!value || typeof value !== 'object') return false
  const body = value as SystemOneRoutes
  return (
    typeof body.available === 'boolean' &&
    Array.isArray(body.routes) &&
    body.routes.every(
      (route) =>
        route &&
        typeof route.model === 'string' &&
        !!route.model &&
        typeof route.recipe === 'string' &&
        Array.isArray(route.algorithms) &&
        route.algorithms.every((algorithm) => typeof algorithm === 'string') &&
        Array.isArray(route.question_types) &&
        route.question_types.every((type) => typeof type === 'string') &&
        Number.isFinite(route.execution_timeout_ms) &&
        route.execution_timeout_ms >= 0,
    )
  )
}

export function systemOneTargets(
  deployments: SystemOneDeployment[],
  routes: SystemOneRoutes | null,
  directTimeout = 30000,
): SystemOneTarget[] {
  return [
    ...(routes?.available
      ? routes.routes.map(
          (route): SystemOneTarget => ({
            ...route,
            id: route.model,
            key: `route:${route.model}`,
            kind: 'route',
            ready: true,
            surfaces: ['decisions'],
          }),
        )
      : []),
    ...deployments.map(
      (deployment): SystemOneTarget => ({
        ...deployment,
        key: `deployment:${deployment.id}`,
        kind: 'deployment',
        timeout_ms: directTimeout,
      }),
    ),
  ]
}

export function systemOneTargetOptions(targets: SystemOneTarget[]) {
  return targets.map((target) =>
    target.kind === 'route'
      ? {
          value: target.key,
          label: target.model,
          group: 'Automatic routes',
          description: `${target.recipe} · ${target.algorithms.join(' / ')} · ${target.question_types.join(', ')}`,
        }
      : {
          ...systemOneDeploymentOption(target),
          value: target.key,
          group: target.external ? 'External decision APIs' : 'Direct models',
        },
  )
}

/** Whether a test of target needs a credential the user gives for it. */
export function systemOneTargetNeedsCredential(target: SystemOneTarget | undefined): boolean {
  return target?.kind === 'deployment' && !!target.external && target.auth === 'delegated'
}

export function systemOneTargetRequest(target: SystemOneTarget, request: unknown, credential = '') {
  if (target.kind === 'route')
    return { path: '/api/decision-model/routes', body: { model: target.id, request } }
  const given = credential.trim()
  return {
    path: '/api/decision-model/test',
    body:
      target.external && given
        ? { deployment: target.id, request, credential: given }
        : { deployment: target.id, request },
  }
}

export function systemOneTargetClientTimeout(target: SystemOneTarget): number | undefined {
  // A route's execution budget starts after signal evaluation. Only the server
  // can enforce that boundary; the user can cancel waiting at any time.
  if (target.kind === 'route') return undefined
  // Direct inference has a fixed server timeout. Leave transport grace and
  // avoid overflowing the browser's signed 32-bit timer delay.
  return Math.min(2147483647, Math.max(1000, target.timeout_ms) + 10000)
}
