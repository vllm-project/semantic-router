import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  ROUTE_PREVIEW_FORBIDDEN,
  RoutePreviewRefused,
  fetchTopologyConfig,
  testQueryDryRun,
} from './api'
import { runTestQueryPreview } from '../hooks/useTestQuery'
import { previewRecipeName } from '../previewRequest'
import { listRoutingScopes } from '../../../utils/routingScopes'

const mockResponse = (body: unknown, status = 200) => {
  const fetchMock = vi.fn().mockResolvedValue(
    new Response(JSON.stringify(body), {
      status,
      headers: { 'Content-Type': 'application/json' },
    }),
  )
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

describe('live topology preview', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('retains both canonical recipe bindings when a named default coexists with default', async () => {
    const entrypoints = [
      { model_names: ['public/legacy'], recipe: 'default' },
      { model_names: ['public/balanced'], recipe: 'balanced', default: true },
    ]
    vi.stubGlobal(
      'fetch',
      vi.fn((url: string) =>
        Promise.resolve(
          Response.json(
            url.endsWith('/all')
              ? {
                  version: 'v0.5',
                  entrypoints,
                  recipes: [
                    { name: 'default', decisions: [] },
                    { name: 'balanced', decisions: [] },
                  ],
                }
              : {},
          ),
        ),
      ),
    )

    const config = await fetchTopologyConfig()
    expect(config.default_recipe?.name).toBe('balanced')
    expect(config.entrypoints).toEqual(entrypoints)
    const scopes = listRoutingScopes({ ...config }, config.default_recipe?.name)
    for (const {
      model_names: [model],
      recipe,
    } of entrypoints) {
      const scope = scopes.find((candidate) => candidate.id === recipe)
      expect(scope?.entrypointModelNames).toContain(model)
      expect(
        previewRecipeName(scope?.id, model, config.entrypoints, config.default_recipe?.name),
      ).toBe(recipe)
    }
  })

  it('does not give a separate unbound default recipe the named default recipe’s Chat model', async () => {
    const entrypoints = [{ model_names: ['public/balanced'], recipe: 'balanced', default: true }]
    vi.stubGlobal(
      'fetch',
      vi.fn((url: string) =>
        Promise.resolve(
          Response.json(
            url.endsWith('/all')
              ? {
                  version: 'v0.5',
                  entrypoints,
                  recipes: [
                    { name: 'default', decisions: [] },
                    { name: 'balanced', decisions: [] },
                  ],
                }
              : {},
          ),
        ),
      ),
    )

    const config = await fetchTopologyConfig()
    const scopes = listRoutingScopes({ ...config }, config.default_recipe?.name)
    expect(scopes.find((scope) => scope.id === 'default')?.entrypointModelNames).toEqual([])
    expect(scopes.find((scope) => scope.id === 'balanced')?.entrypointModelNames).toEqual([
      'public/balanced',
    ])
    expect(config.entrypoints).toEqual(entrypoints)
  })

  it('preserves unavailable results and tolerates null arrays from older dashboards', async () => {
    mockResponse({
      query: 'hello',
      mode: 'dry-run',
      isAccurate: false,
      matchedSignals: null,
      matchedModels: null,
      highlightedPath: null,
      warning: 'Router API unavailable',
    })

    const result = await testQueryDryRun('hello')
    expect(result).toMatchObject({
      mode: 'dry-run',
      isAccurate: false,
      matchedSignals: [],
      matchedModels: [],
      highlightedPath: [],
      matchedDecision: null,
      warning: 'Router API unavailable',
    })
  })

  it('retains diagnostic traces and signal errors on HTTP 503', async () => {
    const trace = [
      {
        decision_name: 'formal_math_proof',
        state: 'unknown',
        root_trace: {
          node_type: 'NOT',
          state: 'unknown',
          children: [
            {
              node_type: 'leaf',
              signal_type: 'fact_check',
              signal_name: 'verify',
              signal_error: 'unavailable',
            },
          ],
        },
      },
    ]
    mockResponse(
      {
        query: 'prove this theorem',
        mode: 'dry-run',
        isAccurate: true,
        decisionError: 'decision unresolved',
        warning: 'decision unresolved',
        signalErrors: { 'fact_check:verify': 'unavailable' },
        appliedUnknownPolicies: { formal_math_proof: 'fail_request' },
        evalTrace: trace,
        evaluatedRules: [
          {
            decisionName: 'formal_math_proof',
            expression: 'NOT(fact_check:verify)',
            ruleOperator: 'NOT',
            state: 'unknown',
            isMatch: false,
            priority: 100,
            matchedCount: 0,
            totalCount: 1,
          },
        ],
      },
      503,
    )

    const result = await testQueryDryRun('prove this theorem')
    expect(result.isAccurate).toBe(false)
    expect(result.mode).toBe('dry-run')
    expect(result.evalTrace).toEqual(trace)
    expect(result.signalErrors).toEqual({ 'fact_check:verify': 'unavailable' })
    expect(result.appliedUnknownPolicies).toEqual({ formal_math_proof: 'fail_request' })
    expect(result.decisionError).toBe('decision unresolved')
    expect(result.warning).toBe('decision unresolved')
    expect(result.evaluatedRules?.[0]).toMatchObject({
      condition: 'NOT(fact_check:verify)',
      state: 'unknown',
      result: false,
    })
  })

  it('preserves concrete selection separately from candidates and routes the selected entrypoint', async () => {
    const fetchMock = mockResponse({
      query: 'hello',
      mode: 'dry-run',
      isAccurate: true,
      matchedModels: ['backend-b'],
      selectedModel: 'backend-b',
      recommendedModels: ['backend-a', 'backend-b'],
      selectionStatus: 'selected',
      selectionMethod: 'static',
      evaluatedRules: [
        {
          decisionName: 'balance',
          expression: 'AND(domain:math, NOT(OR(keyword:a, keyword:b)))',
          ruleOperator: 'AND',
          state: 'true',
          isMatch: true,
          priority: 100,
          matchedCount: 2,
          totalCount: 2,
        },
      ],
    })

    const result = await testQueryDryRun('hello', 'vllm-sr/balance')
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toEqual({
      query: 'hello',
      mode: 'dry-run',
      model: 'vllm-sr/balance',
    })
    expect(result.selectedModel).toBe('backend-b')
    expect(result.matchedModels).toEqual(['backend-b'])
    expect(result.recommendedModels).toEqual(['backend-a', 'backend-b'])
    expect(result.evaluatedRules?.[0].condition).toBe(
      'AND(domain:math, NOT(OR(keyword:a, keyword:b)))',
    )
  })

  it('reports non-JSON gateway errors without fabricating routing results', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(new Response('gateway timeout', { status: 504 })),
    )
    await expect(testQueryDryRun('hello')).rejects.toThrow('Router preview failed (HTTP 504)')
  })

  it('says plainly when the account may not preview, instead of an HTTP status', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockImplementation(() => Promise.resolve(new Response('Forbidden\n', { status: 403 }))),
    )
    await expect(testQueryDryRun('hello')).rejects.toThrow(RoutePreviewRefused)
    const result = await runTestQueryPreview('hello')
    expect(result.warning).toBe(ROUTE_PREVIEW_FORBIDDEN)
    expect(result.warning).not.toMatch(/HTTP|403|Router preview failed|Preview unavailable/)
    expect(result.refused).toBe(true)
    expect(result.isAccurate).toBe(false)
  })

  it('passes on the wait when previews are limited', async () => {
    mockResponse(
      {
        error: 'preview_rate_limited',
        message: 'Too many route previews. Wait a minute, then try again.',
      },
      429,
    )
    const result = await runTestQueryPreview('hello')
    expect(result.warning).toBe('Too many route previews. Wait a minute, then try again.')
    expect(result.refused).toBe(true)
  })

  it('rejects unrelated JSON error payloads instead of treating them as preview results', async () => {
    mockResponse({ error: 'not authenticated' }, 401)
    await expect(testQueryDryRun('hello')).rejects.toThrow('Router preview failed (HTTP 401)')
  })
})
