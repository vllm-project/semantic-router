import { describe, expect, it } from 'vitest'

import { updateRoute, type RouteInput } from '@/lib/dslMutations'
import type { ASTModelRef, ASTRouteDecl } from '@/types/dsl'

import { astModelToInput, astPluginRefToInput, routeDslPreview } from './editorRoute'

// Model references as the compiler's AST JSON carries them (ModelRefJSON in
// pkg/dsl/ast_json.go): rung and reasoningDescription are omitted when unset.
const at = { Line: 1, Column: 1 }

function ref(model: string, options: Omit<ASTModelRef, 'model' | 'pos'> = {}): ASTModelRef {
  return { model, ...options, pos: at }
}

function routeOf(name: string, models: ASTModelRef[], priority = 10): ASTRouteDecl {
  return { name, priority, when: null, models, plugins: [], pos: at }
}

function block(name: string, priority: number, model: string): string {
  return `ROUTE ${name} {\n  PRIORITY ${priority}\n\n  MODEL ${model}\n}\n`
}

// What the route form submits when it is opened on a route and saved, with the
// fields the user changed (EditorRouteForm: initial state, then input()).
function formInput(route: ASTRouteDecl, edit: Partial<RouteInput> = {}): RouteInput {
  return {
    description: route.description,
    priority: route.priority,
    models: route.models.map(astModelToInput),
    plugins: route.plugins.map(astPluginRefToInput),
    ...edit,
  }
}

function save(source: string, route: ASTRouteDecl, edit: Partial<RouteInput> = {}): string {
  return updateRoute(source, route.name, formInput(route, edit))
}

// The MODEL statement of the first route in a DSL text, one model per line.
function modelStatement(dsl: string): string {
  const match = /^ {2}MODEL [\s\S]*?(?=\n\n|\n\})/m.exec(dsl)
  return match ? match[0].trim() : ''
}

const FAST = 'Prefer fast, direct answers.'
const ISSUE_MODEL = `"qwen3-8b" (reasoning = false, reasoning_description = "${FAST}", rung = 1)`

describe('Builder route form keeps a MODEL reasoning_description and rung', () => {
  it('saves an unchanged route with both options as written', () => {
    const route = routeOf('fast_route', [
      ref('qwen3-8b', { reasoning: false, reasoningDescription: FAST, rung: 1 }),
    ])
    const source = block('fast_route', 10, ISSUE_MODEL)

    const saved = save(source, route)

    expect(modelStatement(saved)).toBe(`MODEL ${ISSUE_MODEL}`)
    expect(saved).toContain('PRIORITY 10')
  })

  it('keeps both options when only the priority changes', () => {
    const route = routeOf('fast_route', [
      ref('qwen3-8b', { reasoning: false, reasoningDescription: FAST, rung: 1 }),
    ])

    const saved = save(block('fast_route', 10, ISSUE_MODEL), route, { priority: 25 })

    expect(saved).toContain('PRIORITY 25')
    expect(saved).not.toContain('PRIORITY 10')
    expect(modelStatement(saved)).toBe(`MODEL ${ISSUE_MODEL}`)
  })

  it.each([
    {
      name: 'reasoning_description with reasoning = false',
      model: ref('qwen3-8b', { reasoning: false, reasoningDescription: FAST }),
      written: `"qwen3-8b" (reasoning = false, reasoning_description = "${FAST}")`,
    },
    {
      name: 'rung without a reasoning_description',
      model: ref('qwen3-8b', { rung: 2 }),
      written: '"qwen3-8b" (rung = 2)',
    },
    {
      name: 'reasoning_description without a rung',
      model: ref('qwen3-8b', { reasoningDescription: FAST }),
      written: `"qwen3-8b" (reasoning_description = "${FAST}")`,
    },
  ])('keeps a $name', ({ model, written }) => {
    const route = routeOf('one_route', [model])

    const saved = save(block('one_route', 10, written), route, { priority: 11 })

    expect(modelStatement(saved)).toBe(`MODEL ${written}`)
  })
})

describe('Builder route form keeps each model reference its own options', () => {
  it('keeps different options on each model, in order', () => {
    const route = routeOf('ladder', [
      ref('model-a', { reasoningDescription: 'Cheap first pass.', rung: 1 }),
      ref('model-b', { reasoning: true, effort: 'high', rung: 2 }),
      ref('model-c', { reasoningDescription: 'Last resort.', rung: 3 }),
    ])
    const written = [
      '"model-a" (reasoning_description = "Cheap first pass.", rung = 1)',
      '"model-b" (reasoning = true, effort = "high", rung = 2)',
      '"model-c" (reasoning_description = "Last resort.", rung = 3)',
    ].join(',\n        ')

    const saved = save(block('ladder', 10, written), route, { priority: 20 })

    expect(modelStatement(saved)).toBe(`MODEL ${written}`)
  })

  it('keeps one model at two reasoning settings on separate rungs', () => {
    const route = routeOf('effort_ladder', [
      ref('qwen3-8b', { reasoning: false, reasoningDescription: FAST, rung: 1 }),
      ref('qwen3-8b', {
        reasoning: true,
        effort: 'high',
        reasoningDescription: 'Think it through.',
        rung: 2,
      }),
    ])
    const written = [
      ISSUE_MODEL,
      '"qwen3-8b" (reasoning = true, effort = "high", reasoning_description = "Think it through.", rung = 2)',
    ].join(',\n        ')

    const saved = save(block('effort_ladder', 10, written), route, { priority: 30 })

    expect(modelStatement(saved)).toBe(`MODEL ${written}`)
  })

  it('writes the options only on the models that have them', () => {
    const route = routeOf('mixed', [
      ref('plain-model'),
      ref('described', { reasoningDescription: FAST }),
      ref('laddered', { rung: 4 }),
      ref('weighted', { weight: 0.5 }),
    ])
    const written = [
      '"plain-model"',
      `"described" (reasoning_description = "${FAST}")`,
      '"laddered" (rung = 4)',
      '"weighted" (weight = 0.5)',
    ].join(',\n        ')

    const saved = save(block('mixed', 10, written), route, { priority: 40 })

    expect(modelStatement(saved)).toBe(`MODEL ${written}`)
  })

  it('keeps the remaining models their own options when one is removed', () => {
    const route = routeOf('ladder', [
      ref('model-a', { reasoningDescription: 'First.', rung: 1 }),
      ref('model-b', { reasoningDescription: 'Second.', rung: 2 }),
      ref('model-c', { reasoningDescription: 'Third.', rung: 3 }),
    ])
    const models = route.models.map(astModelToInput).filter((model) => model.model !== 'model-b')

    const saved = updateRoute(block('ladder', 10, '"model-a"'), 'ladder', {
      ...formInput(route),
      models,
    })

    expect(modelStatement(saved)).toBe(
      `MODEL ${[
        '"model-a" (reasoning_description = "First.", rung = 1)',
        '"model-c" (reasoning_description = "Third.", rung = 3)',
      ].join(',\n        ')}`,
    )
  })

  it('keeps the existing models their options when a model is added or another option is edited', () => {
    const route = routeOf('ladder', [
      ref('model-a', { reasoningDescription: 'First.', rung: 1 }),
      ref('model-b', { rung: 2 }),
    ])
    const [first, second] = route.models.map(astModelToInput)
    // The form merges a field patch into the model it edits.
    const models = [{ ...first, effort: 'low' }, second, { model: 'model-new' }]

    const saved = updateRoute(block('ladder', 10, '"model-a"'), 'ladder', {
      ...formInput(route),
      models,
    })

    expect(modelStatement(saved)).toBe(
      `MODEL ${[
        '"model-a" (effort = "low", reasoning_description = "First.", rung = 1)',
        '"model-b" (rung = 2)',
        '"model-new"',
      ].join(',\n        ')}`,
    )
  })

  it('leaves the AST model references it was opened with unchanged', () => {
    const route = routeOf('ladder', [
      ref('model-a', { reasoningDescription: 'First.', rung: 1 }),
      ref('model-b', { rung: 2 }),
    ])
    const before = structuredClone(route)
    const input = formInput(route)
    input.models[0].reasoningDescription = 'Edited in the form.'
    input.models[1].rung = 5

    updateRoute(block('ladder', 10, '"model-a"'), 'ladder', input)

    expect(route).toEqual(before)
  })
})

describe('Builder route form writes no options a model reference does not set', () => {
  it('writes a model with neither option as before', () => {
    const route = routeOf('plain', [ref('qwen3-8b', { reasoning: true, weight: 2 })])

    const saved = save(block('plain', 10, '"qwen3-8b"'), route, { priority: 12 })

    expect(modelStatement(saved)).toBe('MODEL "qwen3-8b" (reasoning = true, weight = 2)')
    expect(saved).not.toContain('reasoning_description')
    expect(saved).not.toContain('rung')
  })

  it('writes no reasoning_description for an empty one', () => {
    // The compiler treats an empty reasoning_description as unset and omits it from the AST.
    const saved = updateRoute(block('plain', 10, '"qwen3-8b"'), 'plain', {
      priority: 12,
      models: [{ model: 'qwen3-8b', reasoningDescription: '' }],
      plugins: [],
    })

    expect(modelStatement(saved)).toBe('MODEL "qwen3-8b"')
  })

  it('writes nothing for options present but undefined', () => {
    const saved = updateRoute(block('plain', 10, '"qwen3-8b"'), 'plain', {
      priority: 12,
      models: [{ model: 'qwen3-8b', reasoningDescription: undefined, rung: undefined }],
      plugins: [],
    })

    expect(modelStatement(saved)).toBe('MODEL "qwen3-8b"')
  })

  it.each([0, 1, 7, Number.MAX_SAFE_INTEGER, -1])('writes a rung of %i as a number', (rung) => {
    // The AST omits a zero rung, which the compiler reads as no rung; one the form holds is
    // written as is. The config validator rejects a negative rung, so it is not hidden here.
    const saved = updateRoute(block('plain', 10, '"qwen3-8b"'), 'plain', {
      priority: 12,
      models: [{ model: 'qwen3-8b', rung }],
      plugins: [],
    })

    expect(modelStatement(saved)).toBe(`MODEL "qwen3-8b" (rung = ${rung})`)
  })
})

describe('Builder route form keeps a reasoning_description character for character', () => {
  it.each([
    {
      name: 'quotation marks',
      text: 'Say "hi" before "bye".',
      literal: String.raw`"Say \"hi\" before \"bye\"."`,
    },
    {
      name: 'backslashes',
      text: String.raw`Paths like C:\models\fast and \n stay`,
      literal: String.raw`"Paths like C:\\models\\fast and \\n stay"`,
    },
    {
      name: 'newlines and tabs',
      text: 'First line\nSecond\tline\r\n',
      literal: String.raw`"First line\nSecond\tline\r\n"`,
    },
    { name: 'Chinese text', text: '优先快速、直接的回答。', literal: '"优先快速、直接的回答。"' },
    {
      name: 'supplementary-plane characters',
      text: 'Fast 🚀 answers, 𝒜𝒷𝒸 and 𠀀',
      literal: '"Fast 🚀 answers, 𝒜𝒷𝒸 and 𠀀"',
    },
    {
      name: 'leading and trailing spaces',
      text: '   padded description   ',
      literal: '"   padded description   "',
    },
    { name: 'only whitespace', text: ' \t ', literal: String.raw`" \t "` },
    {
      name: 'several escapes together',
      text: ' \t"引号" \\ 🚀\n{x} (y), z = 1\u0001 ',
      literal: String.raw`" \t\"引号\" \\ 🚀\n{x} (y), z = 1\u0001 "`,
    },
  ])('keeps $name', ({ text, literal }) => {
    const route = routeOf('described', [ref('qwen3-8b', { reasoningDescription: text, rung: 1 })])
    const written = `"qwen3-8b" (reasoning_description = ${literal}, rung = 1)`

    const saved = save(block('described', 10, written), route, { priority: 50 })

    expect(modelStatement(saved)).toBe(`MODEL ${written}`)
  })
})

describe('Builder route form save path around the model options', () => {
  it('keeps the other options of a model reference', () => {
    const route = routeOf('full', [
      ref('qwen3-8b', {
        reasoning: true,
        effort: 'medium',
        mode: 'enabled',
        lora: 'support-adapter',
        paramSize: '8b',
        weight: 0.75,
        reasoningDescription: FAST,
        rung: 2,
      }),
    ])
    const written =
      '"qwen3-8b" (mode = "enabled", reasoning = true, effort = "medium", ' +
      `reasoning_description = "${FAST}", lora = "support-adapter", param_size = "8b", ` +
      'weight = 0.75, rung = 2)'

    const saved = save(block('full', 10, '"qwen3-8b"'), route, { priority: 60 })

    expect(modelStatement(saved)).toBe(`MODEL ${written}`)
  })

  it('previews the same reasoning_description and rung on each model as the save writes', () => {
    const route = routeOf('ladder', [
      ref('model-a', { reasoning: false, reasoningDescription: 'Say "fast".\n', rung: 1 }),
      ref('model-b', { rung: 2 }),
      ref('model-c', { reasoningDescription: '优先 🚀' }),
      ref('model-d'),
    ])
    const input = formInput(route, { priority: 70 })
    const options = (statement: string) =>
      statement
        .split('\n')
        .map((line) => [
          /reasoning_description = ("(?:[^"\\]|\\.)*")/.exec(line)?.[1],
          /\brung = (-?\d+)/.exec(line)?.[1],
        ])

    const saved = modelStatement(updateRoute(block('ladder', 10, '"model-a"'), 'ladder', input))
    const preview = modelStatement(
      routeDslPreview('ladder', '', input.priority, '', input.models, undefined, input.plugins),
    )

    expect(options(saved)).toEqual([
      [String.raw`"Say \"fast\".\n"`, '1'],
      [undefined, '2'],
      ['"优先 🚀"', undefined],
      [undefined, undefined],
    ])
    expect(options(preview)).toEqual(options(saved))
  })

  it('writes the same route again when a saved route is saved unchanged', () => {
    const route = routeOf('ladder', [
      ref('model-a', { reasoningDescription: ' a\t"b" \\ 🚀 ', rung: 1 }),
      ref('model-b', { rung: 2 }),
    ])

    const once = save(block('ladder', 10, '"model-a"'), route, { priority: 80 })
    const twice = save(once, route, { priority: 80 })

    expect(modelStatement(once)).toBe(
      `MODEL ${[
        String.raw`"model-a" (reasoning_description = " a\t\"b\" \\ 🚀 ", rung = 1)`,
        '"model-b" (rung = 2)',
      ].join(',\n        ')}`,
    )
    expect(twice).toBe(once)
  })

  it('leaves the other routes of the source as written', () => {
    const other = block(
      'other_route',
      5,
      `"model-z" (reasoning_description = "Keep me.", rung = 3)`,
    )
    const route = routeOf('edited', [ref('model-a', { reasoningDescription: FAST, rung: 1 })])
    const source = `${block('edited', 10, '"model-a"')}\n${other}`

    const saved = save(source, route, { priority: 90 })

    expect(saved.endsWith(other)).toBe(true)
    expect(modelStatement(saved)).toBe(
      `MODEL "model-a" (reasoning_description = "${FAST}", rung = 1)`,
    )
  })
})
