import { describe, expect, it } from 'vitest'
import {
  isSystemOneRoutes,
  systemOneTargetNeedsCredential,
  systemOneTargetOptions,
  systemOneTargetRequest,
  systemOneTargets,
  systemOneTargetClientTimeout,
} from './systemOneTargets'

const routes = {
  available: true,
  routes: [
    {
      model: 'vllm-sr/auto',
      recipe: 'typed',
      algorithms: ['escalate'],
      question_types: ['choice', 'score', 'noul'],
      execution_timeout_ms: 120000,
    },
  ],
}
const deployment = {
  id: 'vllm-sr/auto',
  model: 'Decision 2.0',
  ready: true,
  question_types: ['choice'],
  surfaces: ['decisions'],
}

describe('System One target contract', () => {
  it('separates API entrypoints from similarly named deployments and groups labels once', () => {
    const targets = systemOneTargets([deployment], routes)
    expect(new Set(targets.map((target) => target.key)).size).toBe(2)
    const options = systemOneTargetOptions(targets)
    expect(options.map((option) => option.group)).toEqual(['Automatic routes', 'Direct models'])
    expect(options[0].label).toBe('vllm-sr/auto')
    expect(options[0].description).not.toContain('vllm-sr/auto')
    expect(systemOneTargetRequest(targets[0], { state: 'hello' })).toEqual({
      path: '/api/decision-model/routes',
      body: { model: 'vllm-sr/auto', request: { state: 'hello' } },
    })
    expect(systemOneTargetRequest(targets[1], {})).toEqual({
      path: '/api/decision-model/test',
      body: { deployment: 'vllm-sr/auto', request: {} },
    })
  })
  it('lets the server time routed execution after signals and bounds direct requests', () => {
    const targets = systemOneTargets([deployment], routes)
    const route = targets.find((target) => target.kind === 'route')!
    const direct = targets.find((target) => target.kind === 'deployment')!
    expect(systemOneTargetClientTimeout(route)).toBeUndefined()
    expect(systemOneTargetClientTimeout({ ...route, execution_timeout_ms: 1 })).toBeUndefined()
    expect(systemOneTargetClientTimeout(direct)).toBe(40000)
    expect(systemOneTargetClientTimeout({ ...direct, timeout_ms: 1e15 })).toBe(2147483647)
  })
  it('keeps direct models when route discovery is unavailable and rejects malformed deadlines', () => {
    expect(systemOneTargets([deployment], null)).toHaveLength(1)
    expect(systemOneTargets([deployment], { ...routes, available: false })).toHaveLength(1)
    expect(isSystemOneRoutes(routes)).toBe(true)
    expect(
      isSystemOneRoutes({
        ...routes,
        routes: [{ ...routes.routes[0], execution_timeout_ms: '120000' }],
      }),
    ).toBe(false)
    expect(
      isSystemOneRoutes({
        ...routes,
        routes: [{ ...routes.routes[0], execution_timeout_ms: Infinity }],
      }),
    ).toBe(false)
  })
})

describe('external decision API targets', () => {
  const external = {
    id: 'remote-decider',
    model: 'synthetic-decider',
    ready: true,
    question_types: ['choice', 'score'],
    surfaces: ['decisions'],
    external: true,
    endpoint: 'https://decisions.example.test/v1/systemone',
    auth: 'delegated' as const,
  }

  it('lists an external decision API as its own group, by host', () => {
    const options = systemOneTargetOptions(systemOneTargets([deployment, external], null))
    expect(options.map((option) => option.group)).toEqual([
      'Direct models',
      'External decision APIs',
    ])
    expect(options[1].description).toContain('External API at decisions.example.test')
    expect(options[1].description).toContain('your credential')
  })

  it('sends a credential only with a test of an external decision API', () => {
    const [direct, remote] = systemOneTargets([deployment, external], null)
    expect(systemOneTargetNeedsCredential(remote)).toBe(true)
    expect(systemOneTargetNeedsCredential(direct)).toBe(false)
    expect(systemOneTargetRequest(remote, { state: 'synthetic' }, '  given  ')).toEqual({
      path: '/api/decision-model/test',
      body: { deployment: 'remote-decider', request: { state: 'synthetic' }, credential: 'given' },
    })
    expect(systemOneTargetRequest(remote, { state: 'synthetic' })).toEqual({
      path: '/api/decision-model/test',
      body: { deployment: 'remote-decider', request: { state: 'synthetic' } },
    })
    expect(systemOneTargetRequest(direct, { state: 'synthetic' }, 'given').body).not.toHaveProperty(
      'credential',
    )
  })
})
