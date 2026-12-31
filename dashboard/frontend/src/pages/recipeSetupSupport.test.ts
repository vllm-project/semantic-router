import { describe, expect, it } from 'vitest'

import type { RecipeSetupView, SetupDocument } from '../types/recipeSetup'
import {
  batchFitIssues,
  batchOutcome,
  bindingTest,
  capabilityFit,
  completedSteps,
  decisionsUsingGroup,
  endpointURL,
  filterModels,
  formatNames,
  formatTokens,
  modelKeyLabel,
  modelVendor,
  nextDecisionNeedingModel,
  notOnSourcesLabel,
  positionReason,
  recommendedCoverage,
  recommendedVendors,
  replacementSlots,
  routingReadings,
  singleModelDecisions,
  skippedPositions,
  slotLabel,
  slotName,
  slotsNeedingModel,
  stillMovingDecisions,
  styleProviders,
} from './recipeSetupSupport'

const document: SetupDocument = {
  schema: 'vllm-sr/recipe-setup/v1',
  recipe: { id: 'coding', title: 'Coding', version: '1.0.0', entrypoint: 'vllm-sr/coding' },
  selection: {
    recipe: 'coding',
    version: '1.0.0',
    style: 'frontier-api',
    decision_model: 'vllm-sr/d3-turbo',
  },
  styles: [{ id: 'frontier-api', title: 'Frontier API' }],
  groups: [
    {
      id: 'fast',
      kind: 'level',
      title: 'Fast',
      positions: [{ model: 'anthropic/claude-haiku-5.5', provider: 'anthropic' }],
      needs: { tools: true },
    },
    {
      id: 'general',
      kind: 'level',
      title: 'General',
      positions: [
        { model: 'anthropic/claude-sonnet-5.5', provider: 'anthropic' },
        { model: 'google/gemini-4-hydrogen', provider: 'gemini' },
      ],
      needs: { tools: true },
    },
    {
      id: 'vision',
      kind: 'pool',
      title: 'Vision',
      positions: [{ model: 'x', provider: 'gemini' }],
      needs: {},
    },
  ],
  decisions: [
    { name: 'quick', kind: 'fresh', steps: [{ group: 'fast', slots: ['fast'], needs: {} }] },
    {
      name: 'implement',
      kind: 'fresh',
      steps: [{ group: 'general', slots: ['general', 'general.1'], needs: {} }],
    },
    { name: 'refuse', kind: 'blocks', steps: [] },
  ],
}

describe('recipe setup support', () => {
  it('names positions by level and choice, and pool members by number', () => {
    expect(slotLabel(document.groups[1], 0)).toBe('General · first choice')
    expect(slotLabel(document.groups[1], 1)).toBe('General · second choice')
    expect(slotLabel(document.groups[2], 0)).toBe('Vision · 1')
  })

  it('writes token counts the way model cards do', () => {
    expect(formatTokens(1_000_000)).toBe('1M')
    expect(formatTokens(131072)).toBe('128K')
    expect(formatTokens(200000)).toBe('200K')
    expect(formatTokens(undefined)).toBe('—')
    expect(modelKeyLabel('lab-gateway/mock/fast@chat_completions')).toBe('lab-gateway/mock/fast')
  })

  it('lists the providers a style needs, the busiest first', () => {
    expect(styleProviders(document)).toEqual([
      { provider: 'anthropic', positions: 2 },
      { provider: 'gemini', positions: 2 },
    ])
  })

  it('finds the decisions a group serves', () => {
    expect(decisionsUsingGroup(document, 'general')).toEqual(['implement'])
    expect(decisionsUsingGroup(document, 'vision')).toEqual([])
  })

  it('takes a capability from the test call, else from the facts', () => {
    expect(capabilityFit({ capabilities: ['tools'] }, 'tools')).toBe('yes')
    expect(capabilityFit({ capabilities: ['tools'] }, 'tools', { ok: false })).toBe('no')
    expect(capabilityFit({}, 'tools', { ok: true })).toBe('yes')
    expect(capabilityFit({}, 'vision')).toBe('unknown')
    expect(capabilityFit({ modalities: { input: ['text', 'image'] } }, 'vision')).toBe('yes')
  })

  it('points to the first decision that still needs a model', () => {
    expect(
      nextDecisionNeedingModel([
        { name: 'refuse', state: 'exempt', live: 0, needed: 0 },
        { name: 'quick', state: 'ready', live: 1, needed: 1 },
        { name: 'implement', state: 'failing', live: 0, needed: 1 },
      ])?.name,
    ).toBe('implement')
  })

  it('warns of ready decisions with one live model, and names where it comes from', () => {
    const decisions = [
      {
        name: 'quick',
        state: 'ready' as const,
        live: 1,
        needed: 1,
        single_model: true,
        steps: [{ group: 'fast', models: ['gw/fast@chat_completions'] }],
      },
      {
        name: 'escalate',
        state: 'ready' as const,
        live: 1,
        needed: 1,
        single_model: true,
        steps: [
          { group: 'fast', skipped: true },
          { group: 'general', models: ['gw/general@chat_completions'] },
          { group: 'general', models: ['gw/general@chat_completions'] },
        ],
      },
      { name: 'implement', state: 'ready' as const, live: 2, needed: 1 },
      { name: 'pictures', state: 'needs_model' as const, live: 0, needed: 1 },
    ]
    expect(singleModelDecisions({ decisions })).toEqual([
      { name: 'quick', groups: ['fast'] },
      { name: 'escalate', groups: ['general'] },
    ])
    expect(formatNames(['quick'])).toBe('quick')
    expect(formatNames(['quick', 'escalate', 'titles'])).toBe('quick, escalate and titles')
    expect(formatNames(['a', 'b', 'c', 'd', 'e', 'f'])).toBe('a, b, c, d and 2 more')
  })

  it('lists what activation leaves out, and why', () => {
    const view: Pick<RecipeSetupView, 'document' | 'readiness'> = {
      document,
      readiness: {
        ready: 2,
        total: 2,
        exempt: 1,
        can_activate: true,
        decisions: [],
        groups: [
          { id: 'fast', live: 1, positions: [{ slot: 'fast.0', state: 'live' }] },
          {
            id: 'general',
            live: 1,
            positions: [
              { slot: 'general.0', state: 'live' },
              {
                slot: 'general.1',
                state: 'failing',
                detail: 'Provider inference returned HTTP 401.',
              },
            ],
          },
          { id: 'vision', live: 0, positions: [{ slot: 'vision.0', state: 'unbound' }] },
        ],
      },
    }
    expect(skippedPositions(view)).toEqual([
      {
        slot: 'general.1',
        label: 'General · second choice',
        reason: 'test call failed: Provider inference returned HTTP 401.',
      },
      { slot: 'vision.0', label: 'Vision · 1', reason: 'not bound' },
    ])
  })

  it('finds the test of a bound model in its API format', () => {
    const tests = [
      {
        connection: 'a',
        model: 'm',
        api_format: 'messages',
        ok: true,
        at: '',
        latency_ms: 1,
        reply: { ok: true },
      },
    ]
    expect(
      bindingTest({ tests }, { connection: 'a', model: 'm', api_format: 'messages', facts: {} })
        ?.ok,
    ).toBe(true)
    expect(
      bindingTest(
        { tests },
        { connection: 'a', model: 'm', api_format: 'chat_completions', facts: {} },
      ),
    ).toBeUndefined()
  })

  it('builds the client endpoint from the public address or the listener', () => {
    expect(endpointURL({ public_base_url: 'https://router.example.com' })).toBe(
      'https://router.example.com/v1',
    )
    expect(endpointURL({ listener_port: 8899 }, { protocol: 'http:', hostname: 'localhost' })).toBe(
      'http://localhost:8899/v1',
    )
  })

  it('marks every step the user went past whose work is done', () => {
    const progress = { finished: false, furthest: 4, connections: 1, canActivate: true }
    expect(completedSteps(progress)).toEqual([true, true, true, true, false, false])
    expect(completedSteps({ ...progress, connections: 0, canActivate: false })).toEqual([
      true,
      false,
      false,
      true,
      false,
      false,
    ])
    expect(completedSteps({ ...progress, furthest: 1 })).toEqual([
      true,
      false,
      true,
      false,
      false,
      false,
    ])
    expect(completedSteps({ ...progress, finished: true })).toEqual([
      true,
      true,
      true,
      true,
      true,
      false,
    ])
  })

  it('lists the positions to replace: models not on their source, recommendations on none', () => {
    const view = {
      document,
      connections: [{ name: 'Gateway' }],
      recommendations: {
        'fast.0': { listing: 'not_listed' as const },
        'general.1': { listing: 'listed' as const, on: [{ connection: 'gw', model: 'g' }] },
        'vision.0': { listing: 'unknown' as const },
      },
      readiness: {
        ready: 0,
        total: 2,
        exempt: 0,
        can_activate: false,
        decisions: [],
        groups: [
          { id: 'fast', live: 0, positions: [{ slot: 'fast.0', state: 'unbound' as const }] },
          {
            id: 'general',
            live: 0,
            positions: [
              {
                slot: 'general.0',
                state: 'not_on_source' as const,
                detail: "Gateway doesn't list x; its test call was answered by y, not x",
              },
              { slot: 'general.1', state: 'unbound' as const },
            ],
          },
          { id: 'vision', live: 0, positions: [{ slot: 'vision.0', state: 'unbound' as const }] },
        ],
      },
    }
    const slots = replacementSlots(view as unknown as RecipeSetupView)
    expect(slots.map((slot) => slot.slot)).toEqual(['fast.0', 'general.0'])
    expect(slots[0].reason).toBe('anthropic/claude-haiku-5.5 is not on Gateway')
    expect(slots[1].reason).toContain('answered by y, not x')
    expect(notOnSourcesLabel([{ name: 'A' }, { name: 'B' }])).toBe('Not on your sources')
    expect(
      positionReason({ slot: 'fast.0', state: 'not_on_source', detail: 'Gateway does not list m' }),
    ).toBe('Gateway does not list m')
  })

  it("reads a preview's signals with the decision model's first, confidences where reported", () => {
    expect(
      routingReadings([
        { type: 'context', name: 'quick-free-context', confidence: 0, confidenceAvailable: false },
        { type: 'systemone', name: 'role:plan', confidence: 0.912, confidenceAvailable: true },
        { type: 'keyword', name: 'cue-wrong', confidence: 1, confidenceAvailable: true },
      ]),
    ).toEqual([
      { label: 'role:plan', confidence: 0.912, model: true },
      { label: 'context: quick-free-context', confidence: undefined, model: false },
      { label: 'keyword: cue-wrong', confidence: 1, model: false },
    ])
  })

  it('names the vendors a style recommends once each, from their catalog cards', () => {
    const cards = [
      {
        id: 'anthropic/claude-haiku-5.5',
        publisher: 'Anthropic',
        presentation: { logo: 'package:anthropic', monogram: 'A', monochrome: true },
      },
      {
        id: 'anthropic/claude-sonnet-5.5',
        publisher: 'Anthropic',
        presentation: { logo: 'package:anthropic', monogram: 'A', monochrome: true },
      },
      {
        id: 'google/gemini-4-hydrogen',
        publisher: 'Google',
        presentation: { logo: 'package:gemini', monogram: 'G', monochrome: false },
      },
    ]
    expect(recommendedVendors(document, cards)).toEqual([
      { logo: 'anthropic', name: 'Anthropic' },
      { logo: 'gemini', name: 'Google' },
      { logo: 'x', name: 'x' },
    ])
    expect(
      modelVendor('qwen/qwen3.8-27b', [
        {
          id: 'qwen/qwen3.8-27b',
          publisher: 'Alibaba / Qwen',
          presentation: { logo: 'package:qwen', monogram: 'Q', monochrome: false },
        },
      ]),
    ).toEqual({ logo: 'qwen', name: 'Alibaba' })
  })

  it('finds the slots that still need a model, and how a batch of them fared', () => {
    const view = {
      document,
      readiness: {
        groups: [
          { id: 'fast', live: 0, positions: [{ slot: 'fast.0', state: 'not_on_source' }] },
          {
            id: 'general',
            live: 1,
            positions: [
              { slot: 'general.0', state: 'live' },
              { slot: 'general.1', state: 'unbound' },
            ],
          },
          {
            id: 'vision',
            live: 0,
            positions: [{ slot: 'vision.0', state: 'lacks_capability', missing: ['image_input'] }],
          },
        ],
      },
    } as unknown as RecipeSetupView
    expect(slotsNeedingModel(view)).toEqual(['fast.0', 'general.1', 'vision.0'])
    expect(slotsNeedingModel(view, 'general')).toEqual(['general.1'])
    expect(slotName(document, 'general.1')).toBe('General · second choice')
    expect(
      batchFitIssues(
        {
          groups: [
            ...document.groups,
            {
              ...document.groups[2],
              id: 'pictures',
              needs: { image_input: true, context_window: 300000 },
            },
          ],
        },
        ['fast.0', 'pictures.0'],
        { contextWindow: 262144, tools: true, vision: false },
      ),
    ).toEqual([{ slot: 'pictures.0', missing: ['image input', 'context ≥ 300K'] }])
    expect(batchOutcome(view, ['fast.0', 'general.0', 'general.1', 'vision.0'])).toEqual({
      live: ['general.0'],
      pending: ['general.1'],
      failed: [
        { slot: 'fast.0', reason: 'its source does not list it' },
        { slot: 'vision.0', reason: 'lacks image input' },
      ],
    })
  })

  it('counts the recommended models a source serves, each once', () => {
    expect(
      recommendedCoverage(document, { not_listed: ['x', 'google/gemini-4-hydrogen'] }),
    ).toEqual({ served: 2, total: 4 })
    expect(recommendedCoverage(document, {})).toEqual({ served: 4, total: 4 })
  })

  it('finds the moving decisions left with one model, which keep it', () => {
    const moving = {
      ...document,
      decisions: [
        ...document.decisions,
        {
          name: 'escalate',
          kind: 'moves' as const,
          steps: [{ group: 'fast', slots: ['fast'], needs: {} }],
        },
      ],
    }
    const readiness = {
      decisions: [
        { name: 'quick', state: 'ready' as const, live: 1, needed: 1, single_model: true },
        { name: 'escalate', state: 'ready' as const, live: 1, needed: 1, single_model: true },
      ],
    }
    expect(stillMovingDecisions({ document: moving, readiness })).toEqual(['escalate'])
    readiness.decisions[1].single_model = false
    expect(stillMovingDecisions({ document: moving, readiness })).toEqual([])
  })

  it('filters listed models by every word of a query', () => {
    const models = ['vllm-sr/auto', 'vllm-sr/d3-flash', 'Qwen/Qwen3.8-27B']
    expect(filterModels(models, '')).toEqual(models)
    expect(filterModels(models, 'qwen 27b')).toEqual(['Qwen/Qwen3.8-27B'])
    expect(filterModels(models, 'vllm flash')).toEqual(['vllm-sr/d3-flash'])
  })
})
