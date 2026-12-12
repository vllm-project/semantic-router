export interface DashboardSettings {
  readonlyMode: boolean
  serverReadonly: boolean
  runtimeConfigWritable: boolean
  recipeStoreWritable: boolean
  setupMode: boolean
  platform: string
  envoyUrl: string
  routerEvalEndpoint: string
  /** Memory the container runtime gives the dashboard, or 0 when unknown. */
  hostMemoryBytes: number
  /** standalone: the Router serves the listeners and there is no Envoy. */
  gateway: Gateway
}

export type Gateway = 'standalone' | 'envoy'

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value)

/** Decode explicit capabilities and optional memory metadata. */
export const decodeDashboardSettings = (value: unknown): DashboardSettings => {
  if (!isRecord(value)) throw new Error('Dashboard settings must be an object')

  const booleanFields = [
    'readonlyMode',
    'serverReadonly',
    'runtimeConfigWritable',
    'recipeStoreWritable',
    'setupMode',
  ] as const
  const stringFields = ['platform', 'envoyUrl', 'routerEvalEndpoint'] as const

  for (const field of booleanFields) {
    if (typeof value[field] !== 'boolean') {
      throw new Error(`Dashboard settings field ${field} must be boolean`)
    }
  }
  for (const field of stringFields) {
    if (typeof value[field] !== 'string') {
      throw new Error(`Dashboard settings field ${field} must be string`)
    }
  }

  const hostMemoryBytes = value.hostMemoryBytes === undefined ? 0 : value.hostMemoryBytes
  if (
    typeof hostMemoryBytes !== 'number' ||
    !Number.isFinite(hostMemoryBytes) ||
    hostMemoryBytes < 0
  ) {
    throw new Error('Dashboard settings field hostMemoryBytes must be a non-negative number')
  }

  return {
    readonlyMode: value.readonlyMode as boolean,
    serverReadonly: value.serverReadonly as boolean,
    runtimeConfigWritable: value.runtimeConfigWritable as boolean,
    recipeStoreWritable: value.recipeStoreWritable as boolean,
    setupMode: value.setupMode as boolean,
    platform: value.platform as string,
    envoyUrl: value.envoyUrl as string,
    routerEvalEndpoint: value.routerEvalEndpoint as string,
    hostMemoryBytes,
    // Dashboards from before the field always fronted the Router with Envoy.
    gateway: value.gateway === 'standalone' ? 'standalone' : 'envoy',
  }
}
