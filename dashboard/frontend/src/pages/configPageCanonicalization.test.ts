import { describe, expect, it } from 'vitest'

import type { ConfigData } from './configPageSupport'
import { validateEntrypointForm } from './configPageEntrypointsRecipesSupport'
import {
  canonicalizeConfigForManagerSave,
  projectCanonicalConfigForManager,
  removeModelCardDataIfUnreferenced,
  routingModelCardReferenceCount,
  writeRoutingModelCard,
} from './configPageCanonicalization'

const sharedConfig = (): ConfigData => ({
  providers: {
    models: [
      { name: 'public-a', catalog: 'openai/gpt-5.4' },
      { name: 'public-b', catalog: 'openai/gpt-5.4' },
    ],
  },
  routing: {
    modelCards: [{ name: 'openai/gpt-5.4', description: 'Approved profile' }],
  },
})

describe('shared routing model card canonicalization', () => {
  it('preserves an existing catalog override when a second alias adds no metadata', () => {
    const config = sharedConfig()

    writeRoutingModelCard(config, 'openai/gpt-5.4', {})

    expect(config.routing?.modelCards).toEqual([
      { name: 'openai/gpt-5.4', description: 'Approved profile' },
    ])
    expect(routingModelCardReferenceCount(config, 'openai/gpt-5.4')).toBe(2)
  })

  it('removes an old override only after the last alias changes catalog or is deleted', () => {
    const config = sharedConfig()
    config.evaluation = {
      records: [
        {
          model: 'openai/gpt-5.4',
          benchmark: 'acme/quality@1.0.0',
          metrics: { score: 0.9 },
        },
      ],
    }
    config.providers!.models[0].catalog = 'anthropic/claude-sonnet-5'

    removeModelCardDataIfUnreferenced(config, 'openai/gpt-5.4')
    expect(config.routing?.modelCards).toHaveLength(1)
    expect(config.evaluation?.records).toHaveLength(1)

    config.providers!.models = config.providers!.models.filter((model) => model.name !== 'public-b')
    removeModelCardDataIfUnreferenced(config, 'openai/gpt-5.4')
    expect(config.routing?.modelCards).toEqual([])
    expect(config.evaluation).toBeUndefined()
  })

  it('allows an explicit edit to clear the shared override', () => {
    const config = sharedConfig()

    writeRoutingModelCard(config, 'openai/gpt-5.4', {}, { removeWhenEmpty: true })

    expect(config.routing?.modelCards).toEqual([])
  })
})

describe('manager load and save', () => {
  const route = (name: string, model: string) => ({
    name,
    description: `Route to ${model}`,
    priority: 100,
    rules: { operator: 'AND' as const, conditions: [{ type: 'keyword', name: 'pricing' }] },
    modelRefs: [{ model, use_reasoning: false }],
  })
  const v05Config = (): ConfigData =>
    ({
      version: 'v0.5',
      providers: { models: [{ name: 'model-a', description: 'Primary model' }] },
      global: { model_catalog: { bindings: { domain: 'judge' } } },
      recipes: [
        {
          name: 'default',
          signals: {
            keywords: [{ name: 'pricing', operator: 'OR', keywords: ['price'] }],
          },
          decisions: [route('pricing-route', 'model-a')],
        },
        { name: 'private', decisions: [route('private-route', 'model-a')] },
      ],
      entrypoints: [
        { model_names: ['vllm-sr/auto'], recipe: 'default', default: true },
        { model_names: ['vllm-sr/private'], recipe: 'private' },
      ],
    }) as unknown as ConfigData

  it('edits the default recipe as the routing profile and saves the same v0.5 configuration', () => {
    const view = projectCanonicalConfigForManager(v05Config())

    expect(view.routing?.modelCards).toEqual([{ name: 'model-a', description: 'Primary model' }])
    expect(view.decisions?.map((decision) => decision.name)).toEqual(['pricing-route'])
    expect(view.recipes?.map((recipe) => recipe.name)).toEqual(['private'])
    expect(canonicalizeConfigForManagerSave(view)).toEqual(v05Config())
  })

  it.each(['review_model', 'memory_model'] as const)(
    'retains the default entrypoint when it sets %s',
    (key) => {
      const original = v05Config()
      original.entrypoints![0][key] = 'vllm-sr/private'
      const view = projectCanonicalConfigForManager(original)
      expect(view.entrypoints?.[0][key]).toBe('vllm-sr/private')
      expect(canonicalizeConfigForManagerSave(view)).toEqual(original)
    },
  )

  it.each([[['tools.defer_loading']], [[]]])(
    'retains the default entrypoint when it sets allow_lossy_translation %j',
    (losses) => {
      const original = v05Config()
      original.entrypoints![0].allow_lossy_translation = losses
      const view = projectCanonicalConfigForManager(original)
      expect(view.entrypoints?.[0].allow_lossy_translation).toEqual(losses)
      expect(canonicalizeConfigForManagerSave(view)).toEqual(original)
    },
  )

  it('retains the default entrypoint when it sets reasoning_effort_policy', () => {
    const original = v05Config()
    original.entrypoints![0].reasoning_effort_policy = 'when_client_unset'
    const view = projectCanonicalConfigForManager(original)
    expect(view.entrypoints?.[0].reasoning_effort_policy).toBe('when_client_unset')
    expect(canonicalizeConfigForManagerSave(view)).toEqual(original)
  })

  it.each([[{ identity: {} }], [{ identity: { headers: { session: 'x-gw-session' } } }]])(
    'retains the default entrypoint when it sets protection %j',
    (protection) => {
      const original = v05Config()
      original.entrypoints![0].protection = protection
      const view = projectCanonicalConfigForManager(original)
      expect(view.entrypoints?.[0].protection).toEqual(protection)
      expect(canonicalizeConfigForManagerSave(view)).toEqual(original)
    },
  )

  it('keeps a protected default alias and its key references when editing entrypoints', () => {
    const original = v05Config()
    const [protectedEntry, privateEntry] = original.entrypoints!
    protectedEntry.client_auth = {
      type: 'bearer_api_key',
      api_key_envs: ['FAST_CURRENT', 'FAST_NEXT'],
    }
    original.entrypoints = [
      { model_names: ['public'], recipe: 'default' },
      protectedEntry,
      privateEntry,
    ]

    const view = projectCanonicalConfigForManager(original)
    expect(canonicalizeConfigForManagerSave(view)).toEqual(original)
    view.entrypoints![1] = validateEntrypointForm(
      { modelNames: 'vllm-sr/auto, fast-v2', recipe: 'default' },
      view,
      [],
      1,
    )
    const saved = canonicalizeConfigForManagerSave(view)
    expect(saved.entrypoints?.[0]).toEqual(original.entrypoints[0])
    expect(saved.entrypoints?.[1]).toEqual({
      ...protectedEntry,
      model_names: ['vllm-sr/auto', 'fast-v2'],
    })
  })

  it('saves the edited signals and decisions of the default recipe', () => {
    const view = projectCanonicalConfigForManager(v05Config())
    view.decisions![0].priority = 300
    view.signals!.keywords![0].keywords = ['price', 'cost']

    const [defaultRecipe] = canonicalizeConfigForManagerSave(view).recipes as unknown as Array<{
      signals: { keywords: Array<{ keywords: string[] }> }
      decisions: Array<{ priority: number }>
    }>

    expect(defaultRecipe.decisions[0].priority).toBe(300)
    expect(defaultRecipe.signals.keywords[0].keywords).toEqual(['price', 'cost'])
  })

  it('round-trips a weighted default entrypoint without injecting a phantom default recipe', () => {
    const rsiCanary = {
      version: 'v0.5',
      providers: { models: [{ name: 'model-a' }] },
      recipes: [
        { name: 'rsi', decisions: [route('base-route', 'model-a')] },
        { name: 'rsi~canary', decisions: [route('canary-route', 'model-a')] },
      ],
      entrypoints: [
        {
          model_names: ['vllm-sr/auto'],
          default: true,
          targets: [
            { recipe: 'rsi', weight: 90 },
            { recipe: 'rsi~canary', weight: 10 },
          ],
        },
      ],
    } as unknown as ConfigData

    const view = projectCanonicalConfigForManager(rsiCanary)
    expect(view.default_recipe?.name).toBe('rsi')
    expect(view.recipes?.map((recipe) => recipe.name)).toEqual(['rsi~canary'])
    expect(view.entrypoints?.[0]).toEqual({
      model_names: ['vllm-sr/auto'],
      default: true,
      targets: [
        { recipe: 'default', weight: 90 },
        { recipe: 'rsi~canary', weight: 10 },
      ],
    })
    expect('recipe' in (view.entrypoints?.[0] ?? {})).toBe(false)

    const saved = canonicalizeConfigForManagerSave(view)
    expect(saved).toEqual(rsiCanary)
    expect('recipe' in (saved.entrypoints?.[0] ?? {})).toBe(false)
  })
})
