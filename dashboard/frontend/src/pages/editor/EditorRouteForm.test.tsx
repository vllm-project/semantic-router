import { createElement, type ComponentProps } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { updateRoute, type RouteInput, type RouteModelInput } from '@/lib/dslMutations'
import type { ASTModelRef } from '@/types/dsl'

import { TooltipProvider } from '../../ui'
import type { DslPreview, FormFooter } from './EditorForms'
import { EditorRouteForm } from './EditorRouteForm'
import { routeIssues } from './editorRoute'

const rendered = vi.hoisted(() => ({
  footer: undefined as unknown,
  preview: undefined as unknown,
}))

// Static markup cannot be clicked: keep what the form hands to its preview and its footer.
vi.mock('./EditorForms', async (importOriginal) => ({
  ...(await importOriginal<typeof import('./EditorForms')>()),
  DslPreview: (props: unknown) => {
    rendered.preview = props
    return null
  },
  FormFooter: (props: unknown) => {
    rendered.footer = props
    return null
  },
}))

const pos = { Line: 1, Column: 1 }
const source = 'ROUTE r {\n  PRIORITY 1\n  MODEL "old"\n}\n'

// Opens a route with these models in the form, as the Builder does for a parsed DSL source.
function openRoute(models: Omit<ASTModelRef, 'pos'>[]) {
  let input: RouteInput | undefined
  const route = {
    name: 'r',
    priority: 1,
    when: null,
    models: models.map((model) => ({ ...model, pos })),
    plugins: [],
    pos,
  }
  const markup = renderToStaticMarkup(
    createElement(
      TooltipProvider,
      null,
      createElement(EditorRouteForm, {
        route,
        availableModels: [],
        availablePlugins: [],
        onSave: (saved) => {
          input = saved
        },
      }),
    ),
  )
  const footer = rendered.footer as ComponentProps<typeof FormFooter>
  return {
    markup,
    footer,
    preview: (rendered.preview as ComponentProps<typeof DslPreview>).code,
    save: () => {
      footer.onSubmit()
      return updateRoute(source, 'r', input!)
    },
  }
}

// The MODEL statement of a route block, which ends at a blank line or the closing brace.
const modelStatement = (dsl: string) => /^ {2}MODEL [\s\S]*?(?=\n\n|\n\})/m.exec(dsl)?.[0] ?? ''

describe('model rows of an existing route', () => {
  beforeEach(() => {
    rendered.footer = undefined
    rendered.preview = undefined
  })

  it.each<[string, Omit<ASTModelRef, 'pos'>[], string]>([
    ['an empty row', [{ model: 'm' }, { model: '' }], '  MODEL "m"'],
    ['a row of white space', [{ model: 'm' }, { model: ' \t\n' }], '  MODEL "m"'],
    ['several empty rows', [{ model: '' }, { model: 'm' }, { model: '' }], '  MODEL "m"'],
    [
      'an empty row between two models',
      [{ model: 'b', weight: 2 }, { model: '' }, { model: 'a', reasoning: false }],
      '  MODEL "b" (weight = 2),\n        "a" (reasoning = false)',
    ],
    ['the only row, empty', [{ model: '' }], ''],
    ['no rows', [], ''],
  ])('previews and saves the same models: %s', (_, models, expected) => {
    const form = openRoute(models)

    expect(form.footer.problems).toBe(0)
    expect(modelStatement(form.preview)).toBe(expected)
    expect(modelStatement(form.save())).toBe(expected)
  })

  it('saves every attribute of the models around an empty row', () => {
    const attributes = {
      mode: 'enabled',
      reasoning: false,
      effort: 'low',
      lora: 'support-adapter',
      paramSize: '8b',
      weight: 0,
      reasoningFamily: 'qwen3',
    }
    const form = openRoute([{ model: 'a', ...attributes }, { model: '' }, { model: 'b' }])
    const expected =
      '  MODEL "a" (mode = "enabled", reasoning = false, effort = "low", lora = "support-adapter", ' +
      'param_size = "8b", weight = 0, reasoning_family = "qwen3"),\n        "b"'

    expect(modelStatement(form.preview)).toBe(expected)
    expect(modelStatement(form.save())).toBe(expected)
  })

  it('has a change to save when the source holds an empty model', () => {
    expect(openRoute([{ model: 'm' }]).footer.dirty).toBe(false)
    expect(openRoute([{ model: 'm' }, { model: '' }]).footer.dirty).toBe(true)
  })

  it('does not save a row that has settings but no model name', () => {
    const form = openRoute([{ model: 'm' }, { model: ' ', reasoning: false }])

    expect(form.footer.problems).toBe(1)
    expect(form.markup).toContain('Model 2 has settings but no name.')
  })
})

describe('problems of model rows without a name', () => {
  const errors = (models: RouteModelInput[]) =>
    routeIssues('r', models, undefined)
      .filter((issue) => issue.level === 'error')
      .map((issue) => issue.message)

  it.each<[string, Omit<RouteModelInput, 'model'>]>([
    ['mode', { mode: 'enabled' }],
    ['reasoning turned on', { reasoning: true }],
    ['reasoning turned off', { reasoning: false }],
    ['effort', { effort: 'high' }],
    ['lora', { lora: 'support-adapter' }],
    ['paramSize', { paramSize: '8b' }],
    ['weight', { weight: 0.5 }],
    ['a weight of 0', { weight: 0 }],
    ['reasoningFamily', { reasoningFamily: 'qwen3' }],
  ])('asks for the name of a row with %s', (_, settings) => {
    expect(errors([{ model: 'm', ...settings }])).toEqual([])
    expect(errors([{ model: '', ...settings }])).toEqual(['Model 1 has settings but no name.'])
    expect(errors([{ model: '  ', ...settings }])).toEqual(['Model 1 has settings but no name.'])
  })

  it('names each row by its place in the form', () => {
    expect(errors([{ model: '' }, { model: '', weight: 1 }, { model: '', effort: 'low' }])).toEqual(
      ['Model 2 has settings but no name.', 'Model 3 has settings but no name.'],
    )
  })

  it('accepts rows without settings, and a route without models', () => {
    const cleared = {
      mode: '',
      reasoning: undefined,
      effort: '',
      lora: undefined,
      paramSize: undefined,
      weight: undefined,
      reasoningFamily: undefined,
    }

    expect(errors([])).toEqual([])
    expect(errors([{ model: '' }, { model: 'm' }, { model: ' ', ...cleared }])).toEqual([])
  })
})
