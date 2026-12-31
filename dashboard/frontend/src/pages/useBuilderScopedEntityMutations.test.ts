import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { useDSLStore } from '@/stores/dslStore'
import type { DslMutationOutcome } from '@/stores/dslStoreTypes'
import type { DSLFieldObject } from '@/types/dsl'
import { useBuilderScopedEntityMutations } from './useBuilderScopedEntityMutations'

type Mutations = ReturnType<typeof useBuilderScopedEntityMutations>

const setSelection = vi.fn()
const setAddingEntity = vi.fn()

function mutationsIn(recipeName: string | null): Mutations {
  let mutations: Mutations | null = null
  const Probe = () => {
    mutations = useBuilderScopedEntityMutations({ recipeName, setSelection, setAddingEntity })
    return null
  }
  renderToStaticMarkup(createElement(Probe))
  return mutations!
}

const load = (dslSource: string) => useDSLStore.setState({ dslSource, dirty: false })
const current = () => useDSLStore.getState().dslSource
const indent = (source: string) => source.replace(/^(?=.)/gm, '  ')
const route = (priority: number) => ({ priority, models: [{ model: 'm' }], plugins: [] })
const tree =
  'DECISION_TREE t {\n  IF keyword("a") { NAME yes MODEL "m" }\n  ELSE { NAME no MODEL "m" }\n}\n'

// Each kind of entity: its block, and how the Builder updates, deletes and adds it.
interface Kind {
  title: string
  block: (name: string, value: string) => string
  update: (mutations: Mutations, name: string, value: string) => DslMutationOutcome
  remove: (mutations: Mutations, name: string) => DslMutationOutcome
  add?: (mutations: Mutations, name: string, value: string) => DslMutationOutcome
}

const fields = (value: string): DSLFieldObject => ({ description: value })
const block = (header: string, value: string) => `${header} {\n  description: "${value}"\n}\n`

const model: Kind = {
  title: 'model',
  block: (name, value) => block(`MODEL ${name}`, value),
  update: (mutations, name, value) => mutations.handleUpdateModelFields(name, fields(value)),
  remove: (mutations, name) => mutations.handleDeleteEntity('model', name),
}
const scopedKinds: Kind[] = [
  {
    title: 'signal',
    block: (name, value) => block(`SIGNAL keyword ${name}`, value),
    update: (mutations, name, value) =>
      mutations.handleUpdateSignalFields('keyword', name, fields(value)),
    remove: (mutations, name) => mutations.handleDeleteEntity('signal', name, 'keyword'),
    add: (mutations, name, value) => mutations.handleAddSignal('keyword', name, fields(value)),
  },
  {
    title: 'plugin',
    block: (name, value) => block(`PLUGIN ${name} system_prompt`, value),
    update: (mutations, name, value) =>
      mutations.handleUpdatePluginFields(name, 'system_prompt', fields(value)),
    remove: (mutations, name) => mutations.handleDeleteEntity('plugin', name, 'system_prompt'),
    add: (mutations, name, value) =>
      mutations.handleAddPlugin(name, 'system_prompt', fields(value)),
  },
  {
    title: 'projection partition',
    block: (name, value) => block(`PROJECTION partition ${name}`, value),
    update: (mutations, name, value) =>
      mutations.handleUpdateProjectionPartitionFields(name, fields(value)),
    remove: (mutations, name) => mutations.handleDeleteEntity('projection-partition', name),
    add: (mutations, name, value) => mutations.handleAddProjectionPartition(name, fields(value)),
  },
  {
    title: 'projection score',
    block: (name, value) => block(`PROJECTION score ${name}`, value),
    update: (mutations, name, value) =>
      mutations.handleUpdateProjectionScoreFields(name, fields(value)),
    remove: (mutations, name) => mutations.handleDeleteEntity('projection-score', name),
    add: (mutations, name, value) => mutations.handleAddProjectionScore(name, fields(value)),
  },
  {
    title: 'projection mapping',
    block: (name, value) => block(`PROJECTION mapping ${name}`, value),
    update: (mutations, name, value) =>
      mutations.handleUpdateProjectionMappingFields(name, fields(value)),
    remove: (mutations, name) => mutations.handleDeleteEntity('projection-mapping', name),
    add: (mutations, name, value) => mutations.handleAddProjectionMapping(name, fields(value)),
  },
  {
    title: 'route',
    block: (name, value) => `ROUTE ${name} {\n  PRIORITY ${value}\n\n  MODEL "m"\n\n}\n`,
    update: (mutations, name, value) => mutations.handleUpdateRoute(name, route(Number(value))),
    remove: (mutations, name) => mutations.handleDeleteEntity('route', name),
    add: (mutations, name, value) => mutations.handleAddRoute(name, route(Number(value))),
  },
]

beforeEach(() => {
  setSelection.mockClear()
  setAddingEntity.mockClear()
  load('')
})

describe.each([model, ...scopedKinds])('Builder mutations of a $title', (kind) => {
  it('reports an edit that was written', () => {
    load(kind.block('a', '1') + kind.block('b', '1'))
    expect(kind.update(mutationsIn(null), 'a', '2')).toBe('applied')
    expect(current()).toBe(kind.block('a', '2') + kind.block('b', '1'))
    expect(useDSLStore.getState().dirty).toBe(true)
  })

  it('tells an edit without changes from an entity that is not in the source', () => {
    const source = kind.block('a', '1')
    load(source)
    expect(kind.update(mutationsIn(null), 'a', '1')).toBe('unchanged')
    expect(kind.update(mutationsIn(null), 'missing', '1')).toBe('not-found')
    expect(kind.remove(mutationsIn(null), 'missing')).toBe('not-found')
    expect(current()).toBe(source)
    expect(useDSLStore.getState().dirty).toBe(false)
  })

  it('reports a deleted entity', () => {
    load(kind.block('a', '1') + kind.block('b', '1'))
    expect(kind.remove(mutationsIn(null), 'a')).toBe('applied')
    expect(current()).toBe(kind.block('b', '1'))
  })

  it('applies the next edit after one that failed', () => {
    load(kind.block('b', '1'))
    expect(kind.update(mutationsIn(null), 'a', '2')).toBe('not-found')
    load(kind.block('a', '1'))
    expect(kind.update(mutationsIn(null), 'a', '2')).toBe('applied')
    expect(kind.update(mutationsIn(null), 'a', '3')).toBe('applied')
    expect(current()).toBe(kind.block('a', '3'))
  })
})

describe.each(scopedKinds)('Builder mutations of a $title in a recipe', (kind) => {
  const recipe = (name: string, value: string) =>
    `RECIPE ${name} {\n${indent(kind.block('a', value))}}\n`

  it('changes only the active recipe when another one uses the name', () => {
    load(recipe('alpha', '1') + recipe('beta', '1'))
    expect(kind.update(mutationsIn('beta'), 'a', '2')).toBe('applied')
    expect(current()).toBe(recipe('alpha', '1') + recipe('beta', '2'))
    expect(kind.update(mutationsIn('beta'), 'a', '2')).toBe('unchanged')
  })

  it('does not take an entity of another recipe for its own', () => {
    const source = recipe('alpha', '1') + 'RECIPE beta {\n  # empty\n}\n'
    load(source)
    expect(kind.update(mutationsIn('beta'), 'a', '2')).toBe('not-found')
    expect(kind.remove(mutationsIn('beta'), 'a')).toBe('not-found')
    expect(current()).toBe(source)
  })

  // Putting the recipe back would move the comment, or change the indentation, for no edit.
  it.each([
    ['a comment after its header', `RECIPE office { # staff\n${indent(kind.block('a', '1'))}}\n`],
    ['uneven indentation', `RECIPE office {\n      # staff\n${indent(kind.block('a', '1'))}}\n`],
  ])('leaves a recipe with %s as written when nothing was edited', (_, source) => {
    load(source)
    expect(kind.update(mutationsIn('office'), 'missing', '2')).toBe('not-found')
    expect(kind.remove(mutationsIn('office'), 'missing')).toBe('not-found')
    expect(current()).toBe(source)
  })

  it('opens a new entity only when its recipe is found', () => {
    const source = recipe('alpha', '1')
    load(source)
    expect(kind.add!(mutationsIn('missing'), 'b', '2')).toBe('not-found')
    expect(current()).toBe(source)
    expect(setSelection).not.toHaveBeenCalled()
    expect(setAddingEntity).not.toHaveBeenCalled()

    expect(kind.add!(mutationsIn('alpha'), 'b', '2')).toBe('applied')
    expect(current()).toContain(indent(kind.block('b', '2')))
    expect(setSelection).toHaveBeenCalledWith(expect.objectContaining({ name: 'b' }))
    expect(setAddingEntity).toHaveBeenCalledWith(null)
  })
})

describe('Builder mutations that cannot be written', () => {
  it.each([
    ['the default routing', null, tree],
    ['a recipe', 'office', `RECIPE office {\n${indent(tree)}}\n`],
  ])('does not find a ROUTE block for a decision tree route of %s', (_, recipeName, source) => {
    load(source)
    expect(mutationsIn(recipeName).handleUpdateRoute('yes', route(777))).toBe('not-found')
    expect(mutationsIn(recipeName).handleDeleteEntity('route', 'yes')).toBe('not-found')
    expect(current()).toBe(source)
  })

  it('leaves the source as written when a value has no DSL form', () => {
    const source = block('SIGNAL keyword a', '1')
    load(source)
    expect(() =>
      mutationsIn(null).handleUpdateSignalFields('keyword', 'a', { threshold: Infinity }),
    ).toThrow(TypeError)
    expect(current()).toBe(source)
  })
})
