import { describe, expect, it } from 'vitest'

import { withRoutingView } from '../pages/configPageCanonicalLayout'
import { buildLargeRouterConfig } from '../testing/largeRouterConfig'
import { listRoutingScopes, type RoutingScopedConfigLike } from '../utils/routingScopes'
import { routingScopeOption } from './routingScopeSelectorSupport'
import {
  nextOptionRow,
  recipeMatchRank,
  recipeMatchRanges,
  recipeRows,
  type RecipeOption,
} from './recipePickerSupport'

const option = (
  id: string,
  group: RecipeOption['group'],
  keywords: string[] = [],
): RecipeOption => ({
  id,
  label: id,
  group,
  keywords,
})

const options = [
  option('default', 'default'),
  option('billing-triage-v2', 'public', ['synthetic/billing-triage']),
  option('atlas-search-v1', 'public', ['synthetic/atlas-search']),
  option('internal-canary', 'internal'),
]

describe('recipeRows', () => {
  it('groups recipes under headers with counts, default first, names in natural order', () => {
    const rows = recipeRows(options)
    expect(
      rows.map((row) => (row.kind === 'header' ? `# ${row.label} ${row.count}` : row.option.id)),
    ).toEqual([
      '# Default 1',
      'default',
      '# With a public model 2',
      'atlas-search-v1',
      'billing-triage-v2',
      '# Without a public model 1',
      'internal-canary',
    ])
  })

  it('lists recent choices first while the search is empty, skipping ones that no longer exist', () => {
    const rows = recipeRows(options, { recent: ['internal-canary', 'gone'] })
    expect(
      rows.slice(0, 2).map((row) => (row.kind === 'header' ? row.label : row.option.id)),
    ).toEqual(['Recent', 'internal-canary'])
    expect(recipeRows(options, { recent: ['internal-canary'], query: 'can' })[0]).toMatchObject({
      kind: 'header',
      label: 'Without a public model',
    })
  })

  it('matches every word, names before public model names, prefixes first', () => {
    expect(recipeMatchRank(options[1], 'billing')).toBe(0)
    expect(recipeMatchRank(options[1], 'triage')).toBe(1)
    expect(recipeMatchRank(options[1], 'synthetic')).toBe(2)
    expect(recipeMatchRank(options[1], 'billing atlas')).toBe(-1)
    expect(recipeMatchRanges('billing-triage-v2', 'TRIAGE v2')).toEqual([
      { start: 8, end: 14 },
      { start: 15, end: 17 },
    ])
  })
})

describe('nextOptionRow', () => {
  const rows = recipeRows(options)
  const optionIndexes = rows.flatMap((row, index) => (row.kind === 'option' ? [index] : []))

  it('skips headers and wraps at the ends', () => {
    expect(nextOptionRow(rows, -1, 1)).toBe(optionIndexes[0])
    expect(nextOptionRow(rows, optionIndexes[0], 1)).toBe(optionIndexes[1])
    expect(nextOptionRow(rows, optionIndexes[0], -1)).toBe(optionIndexes[optionIndexes.length - 1])
  })

  it('steps a page at a time without wrapping', () => {
    expect(nextOptionRow(rows, optionIndexes[0], 1, 8)).toBe(
      optionIndexes[optionIndexes.length - 1],
    )
    expect(nextOptionRow(rows, optionIndexes[2], -1, 8)).toBe(optionIndexes[0])
  })
})

describe('the picker at fleet scale', () => {
  const config = withRoutingView(buildLargeRouterConfig()) as unknown as RoutingScopedConfigLike
  const scopes = listRoutingScopes(config)
  const large = scopes.map(routingScopeOption)

  it('offers every recipe, grouped by whether a public model reaches it', () => {
    expect(large).toHaveLength(640)
    const rows = recipeRows(large)
    const counts = Object.fromEntries(
      rows.flatMap((row) => (row.kind === 'header' ? [[row.label, row.count]] : [])),
    )
    expect(counts).toEqual({ Default: 1, 'With a public model': 548, 'Without a public model': 91 })
  })

  it('filters 640 recipes by name or public model fast enough for every keystroke', () => {
    const started = performance.now()
    for (const query of ['k', 'ke', 'kep', 'kepl', 'kepler', 'kepler c', 'kepler canary'])
      recipeRows(large, { query })
    const perKeystroke = (performance.now() - started) / 7
    expect(perKeystroke).toBeLessThan(25)
    const rows = recipeRows(large, { query: 'kepler canary' })
    expect(rows.filter((row) => row.kind === 'option').length).toBeGreaterThan(0)
    expect(rows.every((row) => row.kind === 'header' || row.option.label.includes('kepler'))).toBe(
      true,
    )
  })

  it('describes a recipe by its counts and public model in one line', () => {
    const public1 = large.find((item) => item.group === 'public')!
    expect(public1.detail).toMatch(/^6 decisions · 6 signals · synthetic\//)
    expect(public1.mono).toBe(true)
    expect(large[0]).toMatchObject({ id: 'default', group: 'default', mono: false })
  })
})
