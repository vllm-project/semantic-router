import { describe, expect, it } from 'vitest'

import { addRoute, updateRoute, type RouteModelInput } from '@/lib/dslMutations'

import { routeDslPreview } from './editorRoute'

// The MODEL statement of a route block, which ends at a blank line or the closing brace.
function modelStatement(dsl: string): string {
  return /^ {2}MODEL [\s\S]*?(?=\n\n|\n\})/m.exec(dsl)?.[0] ?? ''
}

// The MODEL statement the route form previews, and the ones saving and creating the route write.
function modelStatements(models: RouteModelInput[]) {
  const input = { priority: 1, models, plugins: [] }
  return {
    preview: modelStatement(routeDslPreview('r', '', 1, '', models, undefined, [])),
    saved: modelStatement(updateRoute('ROUTE r {\n  PRIORITY 1\n}\n', 'r', input)),
    created: modelStatement(addRoute('', 'r', input)),
  }
}

function expectStatement(models: RouteModelInput[], expected: string) {
  expect(modelStatements(models)).toEqual({
    preview: expected,
    saved: expected,
    created: expected,
  })
}

describe('MODEL statements in the route preview and the saved route', () => {
  it.each<[string, Omit<RouteModelInput, 'model'>, string]>([
    ['no attributes', {}, ''],
    ['mode', { mode: 'enabled' }, ' (mode = "enabled")'],
    ['reasoning turned on', { reasoning: true }, ' (reasoning = true)'],
    ['reasoning turned off', { reasoning: false }, ' (reasoning = false)'],
    ['effort', { effort: 'high' }, ' (effort = "high")'],
    ['lora', { lora: 'support-adapter' }, ' (lora = "support-adapter")'],
    ['paramSize', { paramSize: '8b' }, ' (param_size = "8b")'],
    ['weight', { weight: 0.75 }, ' (weight = 0.75)'],
    ['reasoningFamily', { reasoningFamily: 'qwen3' }, ' (reasoning_family = "qwen3")'],
    [
      'the false and lora combination of the issue',
      { reasoning: false, lora: 'example-adapter' },
      ' (reasoning = false, lora = "example-adapter")',
    ],
    [
      'every attribute, in the saved order',
      {
        reasoningFamily: 'qwen3',
        weight: 0,
        paramSize: '8b',
        lora: 'support-adapter',
        effort: 'low',
        reasoning: false,
        mode: 'enabled',
      },
      ' (mode = "enabled", reasoning = false, effort = "low", lora = "support-adapter", ' +
        'param_size = "8b", weight = 0, reasoning_family = "qwen3")',
    ],
    [
      'undefined and empty attributes',
      {
        mode: '',
        reasoning: undefined,
        effort: '',
        lora: '',
        paramSize: '',
        weight: undefined,
        reasoningFamily: '',
      },
      '',
    ],
  ])('writes %s', (_, attributes, written) => {
    expectStatement([{ model: 'qwen3-8b', ...attributes }], `  MODEL "qwen3-8b"${written}`)
  })

  it('writes each model of a route with its own attributes, in order', () => {
    expectStatement(
      [
        { model: 'model-a', reasoning: false, lora: 'adapter-a' },
        { model: 'model-b' },
        { model: 'model-a', mode: 'enabled', reasoning: true, effort: 'high', weight: 2 },
      ],
      [
        '  MODEL "model-a" (reasoning = false, lora = "adapter-a")',
        '        "model-b"',
        '        "model-a" (mode = "enabled", reasoning = true, effort = "high", weight = 2)',
      ].join(',\n'),
    )
  })

  const text = 'say "hi" \\ C:\\new\n\t(a, b = {c}) # 优先 🚀'
  const literal = String.raw`"say \"hi\" \\ C:\\new\n\t(a, b = {c}) # 优先 🚀"`

  it.each<[string, RouteModelInput, string]>([
    ['the model name', { model: text }, literal],
    ['mode', { model: 'm', mode: text }, `"m" (mode = ${literal})`],
    ['effort', { model: 'm', effort: text }, `"m" (effort = ${literal})`],
    ['lora', { model: 'm', lora: text }, `"m" (lora = ${literal})`],
    ['paramSize', { model: 'm', paramSize: text }, `"m" (param_size = ${literal})`],
    [
      'reasoningFamily',
      { model: 'm', reasoningFamily: text },
      `"m" (reasoning_family = ${literal})`,
    ],
  ])('escapes quotes, backslashes and control characters in %s', (_, model, written) => {
    expectStatement([model], `  MODEL ${written}`)
  })

  it.each<[number, string]>([
    [0, '0'],
    [1, '1'],
    [-0.25, '-0.25'],
    [0.1 + 0.2, '0.30000000000000004'],
    [0.000001, '0.000001'],
    [1e-7, '0.0000001'],
    [-1.25e-9, '-0.00000000125'],
    [Number.MAX_SAFE_INTEGER, '9007199254740991'],
    [2 ** 63, '9223372036854776000.0'],
    [1e21, '1000000000000000000000.0'],
  ])('writes a weight of %d as a DSL number', (weight, written) => {
    expectStatement([{ model: 'm', weight }], `  MODEL "m" (weight = ${written})`)
  })

  it('leaves a model without a name out of the preview', () => {
    const models = [{ model: ' ', lora: 'adapter' }, { model: 'model-b' }]

    expect(modelStatements(models).preview).toBe('  MODEL "model-b"')
  })
})
