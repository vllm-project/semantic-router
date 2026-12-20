import { describe, expect, it } from 'vitest'

import type { RecipeSetupView, SetupDocument } from '../types/recipeSetup'
import {
  bindingTest,
  capabilityFit,
  decisionsUsingGroup,
  endpointURL,
  formatNames,
  formatTokens,
  modelKeyLabel,
  nextDecisionNeedingModel,
  singleModelDecisions,
  skippedPositions,
  slotLabel,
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
})
