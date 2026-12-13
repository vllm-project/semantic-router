import { describe, expect, expectTypeOf, it } from 'vitest'

import { ROUTER_CONFIG_SCHEMA } from '../generated/routerConfigContract'
import type { ProviderModel } from '../types/config'

import {
  buildProviderModelPayload,
  modelReasoningFormData,
  normalizeModelBackendRefs,
  normalizeEvaluationRecords,
  normalizeModelPricing,
  normalizeModelReliability,
} from './configPageModelFormSupport'
import { BACKEND_ENGINES, PROVIDER_LB_POLICIES } from './configPageSupport'
import { newModelFormData } from './configPageModelsSectionSupport'

it('derives backend engines and load-balancing options from the generated contract', () => {
  expect(BACKEND_ENGINES).toEqual(
    ROUTER_CONFIG_SCHEMA.$defs.CanonicalBackendRef.properties.engine.enum.filter(Boolean),
  )
  expect(PROVIDER_LB_POLICIES).toEqual(
    ROUTER_CONFIG_SCHEMA.$defs.ProviderReliability.properties.lb_policy.enum.filter(Boolean),
  )
})

describe('model form backend targets', () => {
  it('keeps every canonical API format in the public dashboard config type', () => {
    expectTypeOf<NonNullable<ProviderModel['api_format']>>().toEqualTypeOf<
      | 'chat_completions'
      | 'responses'
      | 'messages'
      | 'images'
      | 'speech'
      | 'systemone'
      | 'openai'
      | 'anthropic'
    >()

    const models = [
      { name: 'chat', api_format: 'openai' },
      { name: 'responses', api_format: 'responses' },
      { name: 'messages', api_format: 'anthropic' },
      { name: 'painter', api_format: 'images' },
      { name: 'decision', api_format: 'systemone' },
    ] satisfies ProviderModel[]
    expect(models.map((model) => model.api_format)).toEqual([
      'openai',
      'responses',
      'anthropic',
      'images',
      'systemone',
    ])
  })

  it('preserves every canonical backend target field', () => {
    const backend = {
      name: 'hosted-primary',
      endpoint: 'provider.internal:8443',
      protocol: 'https',
      weight: 75,
      provider: 'openai',
      api_version: '2026-09-01',
      chat_path: '/chat/completions',
      api_key: 'test-only-key',
      auth: { header: 'x-api-key', prefix: '', api_key_env: 'PROVIDER_API_KEY' },
      headers: { 'X-Org': 'acme' },
      tls: {
        ca_file: '/etc/vllm-sr/certs/example-corp-ca.pem',
        server_name: 'provider.internal',
        cert_file: '/etc/vllm-sr/certs/router.crt',
        key_file: '/etc/vllm-sr/certs/router.key',
      },
      reasoning_transport: 'top_level_effort',
      engine: 'tensorrt-llm',
      metrics: { port: 8002, path: '/v2/metrics' },
    } as const

    expect(normalizeModelBackendRefs([backend])).toEqual([backend])
    // Every field the Router's schema defines for a backend survives an
    // editor save (the guard from #5195).
    expect(Object.keys(backend).sort()).toEqual(
      Object.keys(ROUTER_CONFIG_SCHEMA.$defs.CanonicalBackendRef.properties).sort(),
    )
  })

  it('keeps backend telemetry metrics through a model save', () => {
    const payload = buildProviderModelPayload('qwen3-8b', {
      backend_refs: [
        {
          name: 'gpu-a',
          endpoint: '10.0.0.1:8000',
          engine: 'vllm',
          metrics: { port: 9100, path: '/custom-metrics' },
        },
      ],
    })

    expect(payload.backend_refs).toEqual([
      {
        name: 'gpu-a',
        endpoint: '10.0.0.1:8000',
        engine: 'vllm',
        metrics: { port: 9100, path: '/custom-metrics' },
      },
    ])
  })

  it('keeps only load-balancing policies accepted by the generated contract', () => {
    for (const policy of PROVIDER_LB_POLICIES) {
      expect(normalizeModelReliability({ lb_policy: policy })).toEqual({ lb_policy: policy })
    }
    expect(normalizeModelReliability({ lb_policy: 'RING_HASH' })).toBeUndefined()
  })

  it('drops an unknown engine and an empty metrics block', () => {
    expect(
      normalizeModelBackendRefs([{ name: 'gpu-a', engine: 'triton', metrics: { port: 0 } }]),
    ).toEqual([{ name: 'gpu-a' }])
  })

  it('preserves an explicitly empty authentication prefix through the model payload', () => {
    const payload = buildProviderModelPayload('private', {
      backend_refs: [
        {
          name: 'raw-key',
          endpoint: 'https://provider.example/v1',
          provider: 'custom-provider',
          auth: { prefix: '' },
        },
      ],
    })

    expect(payload.backend_refs).toEqual([
      {
        name: 'raw-key',
        endpoint: 'https://provider.example/v1',
        provider: 'custom-provider',
        auth: { prefix: '' },
      },
    ])
    expect(Object.prototype.hasOwnProperty.call(payload.backend_refs[0].auth, 'prefix')).toBe(true)
  })

  it.each(['delegated', 'caller'] as const)(
    'keeps a %s credential mode through the model payload',
    (credential) => {
      const backend = {
        name: 'litellm',
        endpoint: 'https://litellm.internal/v1',
        provider: 'openai-compatible',
        auth: { credential },
      }

      expect(normalizeModelBackendRefs([backend])).toEqual([backend])
      expect(
        buildProviderModelPayload('gateway', { backend_refs: [backend] }).backend_refs,
      ).toEqual([backend])
    },
  )

  it('leaves new-model pricing unset until the operator enters a value', () => {
    const form = newModelFormData()

    expect(form).not.toHaveProperty('pricing')
    expect(buildProviderModelPayload('private', form).pricing).toBeUndefined()
  })

  it('preserves explicitly configured zero pricing', () => {
    const pricing = {
      currency: 'USD',
      prompt_per_1m: 0,
      cached_input_per_1m: 0,
      completion_per_1m: 0,
    }

    expect(normalizeModelPricing(pricing)).toEqual(pricing)
    expect(buildProviderModelPayload('private', { pricing }).pricing).toEqual(pricing)
  })

  it('defaults the currency when the operator explicitly enters a zero rate', () => {
    expect(normalizeModelPricing({ prompt_per_1m: 0 })).toEqual({
      prompt_per_1m: 0,
      currency: 'USD',
    })
  })

  it('preserves cache_write_1h_per_1m on model save and defaults currency', () => {
    const pricing = {
      currency: 'USD',
      prompt_per_1m: 3.0,
      cached_input_per_1m: 0.3,
      cache_write_per_1m: 3.75,
      cache_write_1h_per_1m: 6.0,
      completion_per_1m: 15.0,
    }
    expect(normalizeModelPricing(pricing)).toEqual(pricing)
    expect(buildProviderModelPayload('claude-3-5-sonnet', { pricing }).pricing).toEqual(pricing)
    expect(normalizeModelPricing({ cache_write_1h_per_1m: 6.0 })).toEqual({
      cache_write_1h_per_1m: 6.0,
      currency: 'USD',
    })
  })
})

describe('model form catalog and reasoning payloads', () => {
  it('emits catalog identity and leaves built-in reasoning to the catalog', () => {
    expect(
      buildProviderModelPayload('frontier', {
        catalog: 'vendor/frontier-v1',
        reasoning_family: 'gpt',
        provider_model_id: 'frontier-v1',
        backend_refs: [{ name: 'primary', endpoint: 'https://api.example/v1', provider: 'vendor' }],
      }),
    ).toMatchObject({
      name: 'frontier',
      catalog: 'vendor/frontier-v1',
    })
    expect(
      buildProviderModelPayload('frontier', {
        catalog: 'vendor/frontier-v1',
        reasoning_family: 'gpt',
      }).reasoning,
    ).toBeUndefined()
  })

  it('does not synthesize an alias as the upstream ID for a catalog model', () => {
    const model = buildProviderModelPayload('production-alias', {
      catalog: 'openai/gpt-5.6-sol',
      provider_model_id: '',
    })

    expect(model.provider_model_id).toBeUndefined()
  })

  it('preserves an explicit upstream override for a catalog model', () => {
    expect(
      buildProviderModelPayload('production-alias', {
        catalog: 'vendor/frontier-v1',
        provider_model_id: 'frontier-custom-endpoint',
      }).provider_model_id,
    ).toBe('frontier-custom-endpoint')
  })

  it('emits custom reasoning only when catalog is absent', () => {
    expect(
      buildProviderModelPayload('private', {
        reasoning_family: 'qwen3',
      }),
    ).toMatchObject({ name: 'private', reasoning: { family: 'qwen3' } })
  })

  it('round-trips complete inline reasoning fields for custom models', () => {
    const reasoning = {
      type: 'reasoning_effort',
      parameter: 'reasoning_effort',
      activation_parameter: 'enable_thinking',
      levels: ['disabled', 'low', 'high'],
      default: 'low',
      disabled: 'disabled',
    }

    const payload = buildProviderModelPayload('private', modelReasoningFormData(reasoning))

    expect(payload.reasoning).toEqual(reasoning)
  })
})

describe('evaluation records', () => {
  it('normalizes open benchmark metrics without imposing a fixed benchmark schema', () => {
    expect(
      normalizeEvaluationRecords([
        {
          model: ' private-reasoner ',
          benchmark: 'acme/support@1',
          benchmark_profile: ' production-standard ',
          reasoning_effort: ' high ',
          metrics: { resolution_rate: '0.82', invalid: 'not-a-number' },
          metadata: { runtime: 'vllm', tensor_parallel: 2 },
        },
      ]),
    ).toEqual([
      {
        model: 'private-reasoner',
        benchmark: 'acme/support@1',
        benchmark_profile: 'production-standard',
        reasoning_effort: 'high',
        metrics: { resolution_rate: 0.82 },
        metadata: { runtime: 'vllm', tensor_parallel: 2 },
      },
    ])
  })
})

describe('model form reliability', () => {
  it('preserves every canonical reliability field', () => {
    const reliability = {
      lb_policy: 'least_request',
      retry_count: 2,
      retry_on: '5xx,retriable-status-codes',
      consecutive_5xx: 3,
      base_ejection_time: '45s',
      max_ejection_percent: 25,
      health_check_path: '/health',
      health_check_interval: '15s',
      health_check_timeout: '3s',
      connect_timeout: '3s',
      total_timeout: '0s',
      idle_timeout: '45s',
      per_try_timeout: '20s',
      first_byte_timeout: '5s',
      retriable_status_codes: [429, 503],
      retry_back_off_base: '50ms',
      retry_back_off_max: '1s',
      retry_after_max: '30s',
      retry_budget_percent: 25,
      retry_budget_min_concurrency: 4,
    }

    expect(normalizeModelReliability(reliability)).toEqual(reliability)
  })
})
