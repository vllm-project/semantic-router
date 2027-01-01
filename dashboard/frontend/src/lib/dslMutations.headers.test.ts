import { describe, expect, it } from 'vitest'

import { mutateBuilderRecipeSource } from '@/pages/builderPageRoutingScopeSupport'
import {
  addModel,
  addPlugin,
  addRoute,
  addSignal,
  deleteRoute,
  renameSignal,
  updateModel,
  updateRoute,
  updateSignal,
} from './dslMutations'

const edit = (source: string, name: string, recipe: string | null = null) =>
  mutateBuilderRecipeSource(source, recipe, (program) =>
    updateRoute(program, name, routeInput),
  )
const routeInput = { priority: 777, models: [{ model: 'm' }], plugins: [] }
const route = 'ROUTE r {\n  PRIORITY 1\n  MODEL "m"\n}\n'
const savedRoute = updateRoute(route, 'r', routeInput)

describe('finding a route header', () => {
  it('control: finds a plain header', () => {
    expect(edit(route, 'r')).toContain('PRIORITY 777')
  })
  it('finds an indented header', () => {
    expect(edit(route.replace(/^(?=.)/gm, '  '), 'r')).toContain('PRIORITY 777')
  })
  it('finds a name with an escape, as exported from YAML', () => {
    expect(edit(route.replace('ROUTE r', 'ROUTE "a\\u00a0b"'), 'a\u00a0b')).toContain(
      'PRIORITY 777',
    )
  })
  it('finds a route below a comment after the recipe header', () => {
    const source = `RECIPE office { # staff\n${route.replace(/^(?=.)/gm, '  ')}}\n`
    expect(edit(source, 'r', 'office')).toContain('PRIORITY 777')
  })
  it('does not take a line of a string for the header', () => {
    const signal =
      'SIGNAL keyword notes {\n  operator: "OR"\n  keywords: ["see\nROUTE r {\n}"]\n}\n'
    const saved = edit(`${signal}\n${route}`, 'r')
    expect(saved).toContain(signal)
    expect(saved).toContain('PRIORITY 777')
  })
})

describe('a string with a backslash at the end of a CRLF line', () => {
  const crlf = (source: string) => source.replace(/\n/g, '\r\n')
  const model = crlf('MODEL m {\n  description: "a \\\nb"\n}\n')

  it('saves the route below it', () => {
    expect(edit(model + crlf(route), 'r')).toBe(model + savedRoute)
  })
  it('deletes the route below it', () => {
    expect(deleteRoute(model + crlf(route), 'r')).toBe(model)
  })
  it('saves the route of a recipe below it', () => {
    const source = model + crlf(`RECIPE office {\n${route.replace(/^(?=.)/gm, '  ')}}\n`)
    const saved = edit(source, 'r', 'office')
    expect(saved.startsWith(model)).toBe(true)
    expect(saved).toContain('PRIORITY 777')
  })
})

describe('finding the other block headers', () => {
  const signal = 'SIGNAL keyword k {\n  operator: "OR"\n}\n'
  // A block whose string holds a line that looks like a header. To show where a new block of a
  // kind goes, the string is held by a block of another kind.
  const stringWith = (line: string, holder = 'SIGNAL keyword notes') =>
    `${holder} {\n  operator: "OR"\n  keywords: ["see\n${line}\n}"]\n}\n`

  it('updates an indented model', () => {
    expect(updateModel('  MODEL "m" {\n    x: 1\n  }\n', 'm', { x: 2 })).toContain('x: 2')
  })
  it('updates an indented signal', () => {
    expect(updateSignal(`  ${signal}`, 'keyword', 'k', { operator: 'AND' })).toContain(
      'operator: "AND"',
    )
  })
  it('does not take a commented-out header for the block', () => {
    expect(edit(`# ROUTE r {\n${route}`, 'r')).toBe(`# ROUTE r {\n${savedRoute}`)
  })
  it('does not delete a header line in a string', () => {
    const notes = stringWith('ROUTE r {')
    expect(deleteRoute(`${notes}\n${route}`, 'r')).toBe(`${notes}\n`)
  })
  it.each([
    ['route', route, 'ROUTE z {', (s: string) => addRoute(s, 'n', routeInput)],
    ['signal', signal, 'SIGNAL keyword z {', (s: string) => addSignal(s, 'keyword', 'n', { operator: 'OR' })],
    ['model', 'MODEL m {\n  x: 1\n}\n', 'MODEL z {', (s: string) => addModel(s, 'n', { x: 1 })],
    [
      'plugin',
      'PLUGIN p system_prompt {\n  x: 1\n}\n',
      'PLUGIN z system_prompt {',
      (s: string) => addPlugin(s, 'n', 'system_prompt', { x: 1 }),
    ],
  ])('adds a %s after the last block, not after a header line in a string', (kind, first, line, add) => {
    const notes = stringWith(line, kind === 'signal' ? 'MODEL notes' : 'SIGNAL keyword notes')
    const saved = add(`${first}\n${notes}`)
    expect(saved.startsWith(first)).toBe(true)
    expect(saved.endsWith(`\n${notes}`)).toBe(true)
    expect(saved).toContain(' n ')
  })
  it('renames a signal whose name is quoted with an escape', () => {
    expect(renameSignal('SIGNAL keyword "a\\u00a0b" {\n  operator: "OR"\n}\n', 'keyword', 'a\u00a0b', 'c d')).toBe(
      'SIGNAL keyword "c d" {\n  operator: "OR"\n}\n',
    )
  })
  it('finds a recipe after a string that holds its header line', () => {
    const recipe = `RECIPE office {\n${route.replace(/^(?=.)/gm, '  ')}}\n`
    const source = `${stringWith('RECIPE office {')}\n${recipe}`
    const saved = edit(source, 'r', 'office')
    expect(saved).toContain(stringWith('RECIPE office {'))
    expect(saved).toContain('PRIORITY 777')
  })
})

describe('blocks whose headers are easy to confuse', () => {
  const plugin = 'PLUGIN ROUTE system_prompt {\n  content: "hello"\n}\n'
  const named = (source: string) => source.replace('ROUTE r', 'ROUTE system_prompt')

  it('saves ROUTE system_prompt, not PLUGIN ROUTE system_prompt', () => {
    expect(edit(`${plugin}\n${named(route)}`, 'system_prompt')).toBe(
      `${plugin}\n${named(savedRoute)}`,
    )
  })
  it('deletes ROUTE system_prompt, not PLUGIN ROUTE system_prompt', () => {
    expect(deleteRoute(`${plugin}\n${named(route)}`, 'system_prompt')).toBe(`${plugin}\n`)
  })
  it('saves MODEL cache, not PLUGIN MODEL cache', () => {
    const cache = 'PLUGIN MODEL cache {\n  enabled: true\n}\n'
    expect(updateModel(`${cache}MODEL cache {\n  x: 1\n}\n`, 'cache', { x: 2 })).toBe(
      `${cache}MODEL cache {\n  x: 2\n}\n`,
    )
  })

  const recipe = (name: string, body: string) =>
    `RECIPE ${name} {\n${body.replace(/^(?=.)/gm, '  ')}}\n`
  describe.each([
    ['escaped', '"\\ufeffoffice"'],
    ['unescaped', '"\ufeffoffice"'],
  ])('recipe office below one whose name has an %s leading U+FEFF', (_, bomOffice) => {
    const source = recipe(bomOffice, route) + recipe('office', route)

    it.each([
      ['second', 'office', recipe(bomOffice, route), recipe('office', savedRoute)],
      ['first', '\ufeffoffice', recipe(bomOffice, savedRoute), recipe('office', route)],
    ])('saves the route of the %s recipe only', (_, name, first, second) => {
      expect(edit(source, 'r', name)).toBe(first + second)
    })
    it.each([
      ['second', 'office', recipe(bomOffice, route), 'RECIPE office {\n\n}\n'],
      ['first', '\ufeffoffice', `RECIPE ${bomOffice} {\n\n}\n`, recipe('office', route)],
    ])('deletes the route of the %s recipe only', (_, name, first, second) => {
      const deleted = mutateBuilderRecipeSource(source, name, (program) =>
        deleteRoute(program, 'r'),
      )
      expect(deleted).toBe(first + second)
    })
  })
})
