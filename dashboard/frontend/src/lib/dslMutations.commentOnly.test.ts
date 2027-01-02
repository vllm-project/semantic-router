import { describe, expect, it } from 'vitest'

import { mutateBuilderRecipeSource } from '@/pages/builderPageRoutingScopeSupport'

import {
  addModel,
  addPlugin,
  addProjection,
  addProjectionPartition,
  addRoute,
  addSignal,
} from './dslMutations'

type Add = (src: string, name?: string) => string

const model: Add = (src, name = 'a') => addModel(src, name, { description: 'one' })
const signal: Add = (src, name = 'a') => addSignal(src, 'context', name, { min_tokens: '32K' })
const score: Add = (src, name = 'a') => addProjection(src, 'score', name, { method: 'max' })
const partition: Add = (src, name = 'a') => addProjectionPartition(src, name, { default: 'x' })

const modelBlock = 'MODEL a {\n  description: "one"\n}\n'
const signalBlock = 'SIGNAL context a {\n  min_tokens: "32K"\n}\n'
const scoreBlock = 'PROJECTION score a {\n  method: "max"\n}\n'
const partitionBlock = 'PROJECTION partition a {\n  default: "x"\n}\n'

const recipeEntities: [entity: string, add: Add, block: string][] = [
  ['signal', signal, signalBlock],
  ['projection', score, scoreBlock],
  ['projection partition', partition, partitionBlock],
]

const indented = (block: string) => block.replace(/^(?=.)/gm, '  ')

describe.each([['model', model, modelBlock] as const, ...recipeEntities])(
  'first %s of a source without blocks',
  (_entity, add, block) => {
    it.each([
      '# one',
      '# one\n# two',
      '# one\r\n# two',
      '\n  # one',
      '# SIGNAL context a { " } \\ # 信号 🚦',
    ])('starts a new line after the last comment: %j', (src) =>
      expect(add(src)).toBe(`${src}\n${block}\n`),
    )

    it.each(['', '\n', '# one\n', '# one\r\n', '# one\n\n\n', '# one\n\n# two\n'])(
      'adds no line break where there is one: %j',
      (src) => expect(add(src)).toBe(`${src}${block}\n`),
    )

    it('stays between the leading comment and the first other block', () => {
      const route = 'ROUTE r {\n  PRIORITY 1\n}\n'
      expect(add(`# one\n${route}`)).toBe(`# one\n${block}\n${route}`)
    })
  },
)

describe.each(recipeEntities)('first %s of a recipe', (_entity, add, block) => {
  it.each([
    ['one comment', '  # one\n'],
    ['several comments', '  # one\n  # two\n'],
    ['comments around a blank line', '  # one\n\n  # two\n'],
    ['DSL characters in a comment', '  # ROUTE a { " } \\ # 信号 🚦\n'],
    ['no content', ''],
  ])('starts a line of its own: %s', (_title, body) => {
    const src = `RECIPE r {\n${body}}\n`
    const expected = `RECIPE r {\n${body}${indented(block)}}\n`

    expect(mutateBuilderRecipeSource(src, 'r', add)).toBe(expected)

    const crlf = mutateBuilderRecipeSource(src.replace(/\n/g, '\r\n'), 'r', add)
    expect(crlf.replace(/\r\n/g, '\n')).toBe(expected)
  })

  it('keeps the indentation of the comment', () => {
    expect(mutateBuilderRecipeSource('RECIPE r {\n    # one\n}\n', 'r', add)).toMatch(
      /^RECIPE r \{\n {4}# one\n {4}[A-Z]+ \w+ a \{\n/,
    )
  })

  it('leaves the other recipes as they are', () => {
    const recipe = (name: string, body: string) => `RECIPE ${name} {\n  # "${name}" }\n${body}}\n`
    const text = '  PLUGIN t system_prompt {\n    system_prompt: "# one\n\n\n# two"\n  }\n'
    const src = recipe('p', text) + recipe('q', '') + recipe('r', text)

    expect(mutateBuilderRecipeSource(src, 'q', add)).toBe(
      recipe('p', text) + recipe('q', indented(block)) + recipe('r', text),
    )
  })
})

it('adds several blocks one after another below a comment', () => {
  const added = ['a', 'b', 'c'].reduce(
    (src, name) => mutateBuilderRecipeSource(src, 'r', (program) => signal(program, name)),
    'RECIPE r {\n  # one\n}\n',
  )
  const block = (name: string) => indented(signalBlock.replace(' a ', ` ${name} `))

  expect(added).toBe(`RECIPE r {\n  # one\n${block('a')}${block('b')}${block('c')}}\n`)
})

it('still adds after an existing block, whatever its strings hold', () => {
  const src = '# one\nSIGNAL context z {\n  description: "# } \\" {"\n}\n'

  expect(signal(src)).toBe(`${src}\n${signalBlock}`)
  expect(model(src)).toBe(`${src}\n${modelBlock}`)
  expect(score(src)).toBe(`${src}\n${scoreBlock}`)
  expect(partition(src)).toBe(`${src}\n${partitionBlock}`)
})

it('still adds a route and a plugin below a comment', () => {
  const route: Add = (src) => addRoute(src, 'a', { priority: 1, models: [], plugins: [] })
  const plugin: Add = (src) => addPlugin(src, 'a', 'system_prompt', { enabled: true })

  for (const add of [route, plugin]) {
    expect(add('# one')).toBe(`# one${add('')}`)
    expect(mutateBuilderRecipeSource('RECIPE r {\n  # one\n}\n', 'r', add)).toBe(
      `RECIPE r {\n  # one\n${indented(add('').trimStart())}}\n`,
    )
  }
})
