import { describe, expect, it } from 'vitest'
import { parsePreviewEnvelope, previewRecipeName } from './previewRequest'

it('uses the recipe bound to the selected Chat entrypoint', () => {
  const entrypoints = [
    { model_names: ['public/legacy'], recipe: 'default' },
    { model_names: ['public/balanced'], recipe: 'balanced' },
    { api: 'systemone', model_names: ['public/system'], recipe: 'system' },
  ]
  expect(previewRecipeName('default', 'public/legacy', entrypoints, 'balanced')).toBe('default')
  expect(previewRecipeName('balanced', 'public/balanced', entrypoints, 'balanced')).toBe('balanced')
  expect(previewRecipeName('default', 'public/system', entrypoints, 'balanced')).toBe('balanced')
  expect(previewRecipeName('default', 'vllm-sr/auto', entrypoints, 'balanced')).toBe('balanced')
  expect(previewRecipeName('unbound', undefined, entrypoints, 'balanced')).toBe('unbound')
  expect(previewRecipeName('default')).toBe('default')
})

describe('Topology request context', () => {
  it('preserves multimodal messages, tools and metadata', () => {
    const envelope = {
      messages: [
        {
          role: 'user',
          content: [{ type: 'image_url', image_url: { url: 'https://example.com/image.png' } }],
        },
      ],
      metadata: { tenant: 'example' },
      tools: [{ type: 'function', function: { name: 'lookup', parameters: { type: 'object' } } }],
    }
    expect(parsePreviewEnvelope(JSON.stringify(envelope))).toEqual(envelope)
    expect(parsePreviewEnvelope('')).toEqual({})
  })
  it.each([
    'null',
    '[]',
    '{',
    '{"messages":{}}',
    '{"tools":[null]}',
    '{"metadata":{"tenant":3}}',
    '{"model":"other"}',
  ])('rejects invalid or silently ignored input: %s', (value) => {
    expect(() => parsePreviewEnvelope(value)).toThrow()
  })
})
