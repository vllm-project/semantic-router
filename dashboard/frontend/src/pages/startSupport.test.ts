import { readdirSync, readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

import { harnessMark } from '../components/marks/brandMarks'
import type { SetupHarness } from '../types/recipeSetup'
import type { RouterConfig } from './dashboardPageTypes'
import { harnessInfo } from './insightsHarness'
import {
  backendModelLogo,
  buildAgentSnippets,
  buildRequestSnippets,
  buildStartChecklist,
  listPublicModels,
  normalizeBaseUrl,
  resolveGatewayEndpoint,
  selectAgentSnippet,
} from './startSupport'

// GET /api/setup/harnesses as the packaged CLI answers it: recipes/harnesses, in the taxonomy's order.
const LISTED_HARNESSES: SetupHarness[] = [
  ['claude-code', 'Claude Code', 'claude_code', "settings.json's env keys and apiKeyHelper"],
  ['codex', 'Codex CLI', 'codex', 'a vllm-sr profile and provider in config.toml'],
  ['opencode', 'OpenCode', 'opencode', 'a vllm-sr provider in opencode.json'],
  [
    'deepseek-harness',
    'DeepSeek Harness',
    'deepseek_harness',
    "a vllm-sr provider in a profile's cordis.patch.yml",
  ],
  ['openclaw', 'OpenClaw', 'openclaw', 'a vllm-sr provider in openclaw.json'],
  ['antigravity', 'Antigravity', 'antigravity', 'gateway mode in ~/.gemini/config/config.json'],
  ['pi', 'Pi', 'pi', 'a vllm-sr provider in models.json beside yours'],
  [
    'copilot-cli',
    'Copilot CLI',
    'copilot_cli',
    'COPILOT_PROVIDER_* in ~/.copilot/vllm-sr.env, a shell file it loads',
    'preview',
  ],
].map(([id, title, routerId, note, level = 'supported']) => ({
  id,
  title,
  router_id: routerId,
  level: level as SetupHarness['level'],
  command: `vllm-sr connect ${id} --check`,
  note,
  docs: `https://vllm-sr.ai/docs/installation/agent-harness#${id}`,
}))

const config = {
  listeners: [
    { name: 'mgmt-only', port: 9000, apis: { systemone: {} } },
    { name: 'http-8899', port: 8899 },
  ],
  providers: {
    models: [
      { name: 'qwen3-8b', backend_refs: [{ provider: 'vllm' }] },
      { name: 'gpt-5-mini', backend_refs: [{ provider: 'openai' }] },
    ],
  },
  entrypoints: [
    { model_names: ['vllm-sr/balanced'], recipe: 'default', default: true },
    {
      model_names: ['vllm-sr/private', 'private'],
      recipe: 'privacy',
      client_auth: { type: 'bearer_api_key', api_key_envs: ['PRIVATE_KEY'] },
    },
    { api: 'systemone', model_names: ['vllm-sr/auto'], recipe: 'decide' },
  ],
  recipes: [
    {
      name: 'default',
      description: 'Balanced routing',
      routing: {
        signals: { keywords: [{ name: 'code' }], domains: [{ name: 'law' }] },
        decisions: [{ name: 'a', modelRefs: [{ model: 'qwen3-8b' }, { model: 'gpt-5-mini' }] }],
      },
    },
    {
      name: 'privacy',
      routing: { decisions: [{ name: 'p', modelRefs: [{ model: 'qwen3-8b' }] }] },
    },
    { name: 'decide', routing: { decisions: [] } },
  ],
} as unknown as RouterConfig

describe('resolveGatewayEndpoint', () => {
  it('uses the first listener that serves chat, on the dashboard host', () => {
    const endpoint = resolveGatewayEndpoint({
      listeners: config.listeners,
      hostname: 'router.internal',
    })
    expect(endpoint).toMatchObject({
      origin: 'http://router.internal:8899',
      apiBase: 'http://router.internal:8899/v1',
      listener: 'http-8899',
      requiresKey: false,
      source: 'listener',
    })
  })

  it('switches to https for TLS listeners without inferring client auth', () => {
    const endpoint = resolveGatewayEndpoint({
      listeners: [{ name: 'tls', port: 8443, tls: { cert_file: 'a' } }],
      hostname: '0.0.0.0',
    })
    expect(endpoint.origin).toBe('https://localhost:8443')
    expect(endpoint.requiresKey).toBe(false)
  })

  it('falls back to the setup port and lets a typed base URL win', () => {
    expect(resolveGatewayEndpoint({ fallbackPort: 8801, hostname: 'localhost' }).origin).toBe(
      'http://localhost:8801',
    )
    expect(resolveGatewayEndpoint({ fallbackPort: 0, hostname: 'localhost' }).origin).toBe(
      'http://localhost:8899',
    )
    const custom = resolveGatewayEndpoint({
      listeners: config.listeners,
      hostname: 'localhost',
      override: 'https://gateway.example.com/v1/',
    })
    expect(custom).toMatchObject({
      origin: 'https://gateway.example.com',
      apiBase: 'https://gateway.example.com/v1',
      source: 'custom',
    })
  })

  it('prefers the declared public address to the listener guess, and a typed one to both', () => {
    const declared = {
      listeners: config.listeners,
      hostname: 'dashboard.vllm-sr.ai',
      publicBaseUrl: 'https://mom.vllm-sr.ai/',
      publicRequiresKey: true,
    }
    expect(resolveGatewayEndpoint(declared)).toMatchObject({
      origin: 'https://mom.vllm-sr.ai',
      apiBase: 'https://mom.vllm-sr.ai/v1',
      listener: 'http-8899',
      requiresKey: true,
      source: 'public',
    })
    expect(resolveGatewayEndpoint({ ...declared, override: 'http://10.0.0.5:8899' })).toMatchObject(
      { origin: 'http://10.0.0.5:8899', requiresKey: true, source: 'custom' },
    )
    expect(resolveGatewayEndpoint({ ...declared, publicBaseUrl: 'not a url' })).toMatchObject({
      origin: 'http://dashboard.vllm-sr.ai:8899',
      requiresKey: false,
      source: 'listener',
    })
  })

  it('asks for a key at a public address when the deployment requires one', () => {
    const endpoint = resolveGatewayEndpoint({
      listeners: [{ name: 'public', port: 8899 }],
      publicRequiresKey: true,
      hostname: 'localhost',
      publicBaseUrl: 'https://mom.vllm-sr.ai',
    })
    expect(endpoint).toMatchObject({ source: 'public', requiresKey: true })
    expect(
      resolveGatewayEndpoint({
        listeners: config.listeners,
        hostname: 'localhost',
        publicBaseUrl: 'https://mom.vllm-sr.ai',
      }).requiresKey,
    ).toBe(false)
  })

  it('accepts only http(s) base URLs', () => {
    expect(normalizeBaseUrl('ftp://x')).toBeUndefined()
    expect(normalizeBaseUrl('not a url')).toBeUndefined()
    expect(normalizeBaseUrl(' http://a.example:8899/prefix/ ')).toBe('http://a.example:8899/prefix')
  })
})

describe('listPublicModels', () => {
  it('lists chat entrypoints with their recipe facts, then System One entrypoints', () => {
    const models = listPublicModels(config)
    expect(models.map((model) => [model.name, model.api, model.recipe, model.isDefault])).toEqual([
      ['vllm-sr/balanced', 'chat', 'default', true],
      ['vllm-sr/private', 'chat', 'privacy', false],
      ['private', 'chat', 'privacy', false],
      ['vllm-sr/auto', 'systemone', 'decide', false],
    ])
    expect(models.map((model) => model.requiresKey)).toEqual([false, true, true, false])
    expect(models[0]).toMatchObject({
      description: 'Balanced routing',
      decisions: 1,
      signals: 2,
      providers: ['vllm', 'openai'],
    })
  })

  it('keeps the client key requirement when an empty API defaults to chat', () => {
    const models = listPublicModels({
      entrypoints: [
        {
          api: '',
          model_names: ['protected'],
          recipe: 'default',
          client_auth: { type: 'bearer_api_key', api_key_envs: ['CHAT_KEY'] },
        },
      ],
    } as unknown as RouterConfig)
    expect(models[0]).toMatchObject({ name: 'protected', api: 'chat', requiresKey: true })
  })

  it('adds the implicit vllm-sr/auto default when no entrypoint serves the default recipe', () => {
    const models = listPublicModels({ recipes: [{ name: 'default', routing: {} }] })
    expect(models).toHaveLength(1)
    expect(models[0].requiresKey).toBe(false)
    expect(models[0]).toMatchObject({ name: 'vllm-sr/auto', recipe: 'default', isDefault: true })
  })

  it('shows the default model’s logo for a recipe whose decisions name no model', () => {
    const models = listPublicModels({
      providers: {
        defaults: { model: 'qwen3-8b' },
        models: [{ name: 'qwen3-8b', provider_model_id: 'Qwen/Qwen3-8B' }],
      },
      recipes: [{ name: 'default', routing: { decisions: [{ name: 'any' }] } }],
    } as unknown as RouterConfig)
    expect(models[0].providers).toEqual(['qwen'])
  })
})

describe('backendModelLogo', () => {
  it('prefers the card’s logo, then the publishing organisation, then the serving provider', () => {
    const card = {
      name: 'm',
      presentation: { logo: 'package:qwen', monogram: 'Q', monochrome: false },
    }
    expect(
      backendModelLogo('m', {
        name: 'm',
        endpoints: [],
        card_override: card,
        backend_refs: [{ name: 'b', provider: 'vllm' }],
      }),
    ).toBe('qwen')
    expect(
      backendModelLogo('m', { name: 'm', endpoints: [], provider_model_id: 'meta-llama/Llama-3' }),
    ).toBe('meta')
    expect(backendModelLogo('deepseek/deepseek-v4', undefined)).toBe('deepseek')
    expect(
      backendModelLogo('m', {
        name: 'm',
        endpoints: [],
        backend_refs: [{ name: 'b', provider: 'OpenAI' }],
      }),
    ).toBe('openai')
    expect(backendModelLogo('local-model', undefined)).toBe('vllm')
  })
})

describe('snippets', () => {
  const target = {
    origin: 'http://localhost:8899',
    apiBase: 'http://localhost:8899/v1',
    model: 'vllm-sr/balanced',
    requiresKey: false,
  }

  it('builds curl and SDK requests for the chosen model', () => {
    const [curl, python, typescript] = buildRequestSnippets(target)
    expect(curl.code).toContain('curl -sS -i http://localhost:8899/v1/chat/completions')
    expect(curl.code).toContain('"model": "vllm-sr/balanced"')
    expect(curl.code).not.toContain('Authorization')
    expect(python.code).toContain('base_url="http://localhost:8899/v1"')
    expect(python.code).toContain('with_raw_response')
    expect(typescript.code).toContain('.withResponse()')

    const keyed = buildRequestSnippets({ ...target, requiresKey: true })
    expect(keyed[0].code).toContain('Authorization: Bearer $VLLM_SR_API_KEY')
    expect(keyed[1].code).toContain('os.environ["VLLM_SR_API_KEY"]')
  })

  it('builds one connect command per harness the installed vllm-sr lists, in its order', () => {
    const snippets = buildAgentSnippets(LISTED_HARNESSES, target)
    expect(snippets.map((snippet) => snippet.harness)).toEqual(
      LISTED_HARNESSES.map((harness) => harness.id),
    )
    const [claude] = snippets
    expect(claude).toMatchObject({
      label: 'Claude Code',
      routerId: 'claude_code',
      level: 'supported',
    })
    expect(claude.code).toBe(
      'vllm-sr connect claude-code --check \\\n  --base-url http://localhost:8899 \\\n  --model vllm-sr/balanced',
    )
    expect(claude.note).toBe(LISTED_HARNESSES[0].note)
    for (const snippet of snippets) {
      expect(snippet.code).toMatch(new RegExp(`^vllm-sr connect ${snippet.harness} `))
      expect(snippet.code).toContain('--base-url http://localhost:8899')
    }

    // Nothing is added to what the package lists.
    expect(buildAgentSnippets([LISTED_HARNESSES[6]], target).map((s) => s.label)).toEqual(['Pi'])
    expect(buildAgentSnippets([], target)).toEqual([])

    const auto = buildAgentSnippets(LISTED_HARNESSES, {
      ...target,
      model: 'vllm-sr/auto',
      requiresKey: true,
    })
    expect(auto[0].code).not.toContain('--model')
    for (const snippet of auto) {
      expect(snippet.code).toContain("export VLLM_SR_API_KEY='<your entrypoint key>'")
    }
  })

  it('opens the tab a link names, by connect target or Router id', () => {
    const snippets = buildAgentSnippets(LISTED_HARNESSES, target)
    expect(selectAgentSnippet(snippets, null)?.harness).toBe('claude-code')
    expect(selectAgentSnippet(snippets, 'deepseek-harness')?.harness).toBe('deepseek-harness')
    expect(selectAgentSnippet(snippets, 'deepseek_harness')?.harness).toBe('deepseek-harness')
    expect(selectAgentSnippet(snippets, 'pi')?.harness).toBe('pi')
    expect(selectAgentSnippet(snippets, 'zed')?.harness).toBe('claude-code')
    expect(selectAgentSnippet([], 'pi')).toBeUndefined()
  })

  it('has a mark for every harness in the recipes’ harness data', () => {
    const directory = new URL('../../../../recipes/harnesses/', import.meta.url)
    const files = readdirSync(directory, { withFileTypes: true })
      .filter((entry) => entry.isFile() && entry.name.endsWith('.yaml'))
      .map((entry) => readFileSync(new URL(entry.name, directory), 'utf8'))
    const harnesses = files.map((text) => ({
      id: text.match(/^id: (\S+)$/m)?.[1],
      routerId: text.match(/^router_id: (\S+)$/m)?.[1],
    }))
    expect(harnesses.map((harness) => harness.id).sort()).toEqual(
      LISTED_HARNESSES.map((harness) => harness.id).sort(),
    )
    for (const { routerId } of harnesses) {
      expect(harnessInfo(routerId), routerId).toMatchObject({ known: true })
      expect(harnessInfo(routerId)?.logo, routerId).toBeTruthy()
      expect(harnessMark(routerId), routerId).not.toBeNull()
    }
  })
})

describe('buildStartChecklist', () => {
  it('reads the live state of each first-run step', () => {
    const steps = buildStartChecklist({
      status: {
        overall: 'healthy',
        version: 'v0.5.0',
        deployment_type: 'docker',
        services: [],
        models: {
          models: [
            {
              name: 'decision',
              type: 'decision',
              loaded: true,
              state: 'ready',
              metadata: { provider: 'model_runtime', deployment: 'primary' },
            },
          ],
        },
      },
      statusFailed: false,
      config,
      replay: { state: 'ready', count: 3, latestAt: new Date(1_000).toISOString() },
      now: 61_000,
    })
    expect(steps.map((step) => [step.id, step.state])).toEqual([
      ['router', 'done'],
      ['backend', 'done'],
      ['decision-model', 'done'],
      ['first-request', 'done'],
    ])
    expect(steps[0].detail).toBe('Healthy · v0.5.0')
    expect(steps[3].detail).toBe('Last request 1m ago')
  })

  it('marks what is missing and what is still loading', () => {
    const steps = buildStartChecklist({
      status: { overall: 'not_running', deployment_type: 'none', services: [] },
      statusFailed: false,
      config: { providers: { models: [] } },
      replay: { state: 'unavailable', count: 0, reason: 'replay_off' },
    })
    expect(steps.map((step) => step.state)).toEqual(['todo', 'todo', 'todo', 'todo'])
    expect(steps[3].detail).toBe('Router Replay is not recording')

    const loading = buildStartChecklist({
      status: null,
      statusFailed: false,
      config: null,
      replay: { state: 'loading', count: 0 },
    })
    expect(loading.map((step) => step.state)).toEqual(['pending', 'pending', 'pending', 'pending'])
  })

  it('reads the decision model step from the state Models reads when the page has it', () => {
    const base = {
      status: { overall: 'healthy', deployment_type: 'kubernetes', services: [] },
      statusFailed: false,
      config: { providers: { models: [] } },
      replay: { state: 'ready' as const, count: 0 },
    }
    const ready = buildStartChecklist({
      ...base,
      decisionModel: { model: 'vela3-turbo', label: 'Ready', ready: true },
    })
    expect(ready[2]).toMatchObject({ state: 'done', detail: 'vela3-turbo is ready' })
    const degraded = buildStartChecklist({
      ...base,
      decisionModel: { model: 'vela3-turbo', label: 'Degraded capacity', ready: false },
    })
    expect(degraded[2]).toMatchObject({ state: 'todo', detail: 'vela3-turbo · Degraded capacity' })
  })
})

describe('the decision model step', () => {
  it('counts a decision model as deployed by its readiness, not its label', () => {
    const step = (label: string, ready: boolean) =>
      buildStartChecklist({
        status: null,
        statusFailed: false,
        config: null,
        replay: { state: 'loading', count: 0 },
        decisionModel: { model: 'synthetic-decider', label, ready },
      }).find((item) => item.id === 'decision-model')
    expect(step('Answering', true)).toMatchObject({
      state: 'done',
      detail: 'synthetic-decider answers as an external API',
    })
    expect(step('External API', false)).toMatchObject({ state: 'todo' })
    expect(step('Ready', true)).toMatchObject({ state: 'done' })
    // A label the checklist does not know still counts when the model is ready.
    expect(step('Serving', true)).toMatchObject({ state: 'done' })
  })
})
