import { describe, expect, it } from 'vitest'

import { withRoutingView } from '../pages/configPageCanonicalLayout'
import {
  listRoutingScopes,
  projectConfigForRoutingScope,
  type RoutingScopedConfigLike,
} from '../utils/routingScopes'
import { buildLargeRouterConfig, largeConfigTotals } from './largeRouterConfig'

describe('the synthetic fleet-scale config', () => {
  const config = buildLargeRouterConfig()

  it('has the scale the dashboard must handle, with long names', () => {
    expect(largeConfigTotals(config)).toEqual({
      recipes: 640,
      decisions: 3840,
      entrypoints: 549,
      models: 48,
    })
    expect(Math.max(...config.recipes.map((recipe) => recipe.name.length))).toBeGreaterThan(70)
    expect(new Set(config.recipes.map((recipe) => recipe.name)).size).toBe(640)
  })

  it('is the same on every build', () => {
    expect(JSON.stringify(buildLargeRouterConfig({ recipes: 50 }))).toBe(
      JSON.stringify(buildLargeRouterConfig({ recipes: 50 })),
    )
  })
})

describe('routing scopes at fleet scale', () => {
  const config = withRoutingView(buildLargeRouterConfig()) as unknown as RoutingScopedConfigLike

  it('lists 640 recipes with their public model names in one pass', () => {
    const started = performance.now()
    const scopes = listRoutingScopes(config)
    const elapsed = performance.now() - started
    // The default entrypoint's recipe becomes the default scope.
    expect(scopes).toHaveLength(640)
    expect(scopes[1].entrypointModelNames).toEqual([`synthetic/${scopes[1].id}`])
    expect(
      scopes.filter((scope) => !scope.isDefault && scope.entrypointModelNames.length === 0),
    ).toHaveLength(91)
    expect(elapsed).toBeLessThan(100)
  })

  it('projects one recipe without copying the whole config', () => {
    const scopes = listRoutingScopes(config)
    const target = scopes[200].id
    const started = performance.now()
    const projected = projectConfigForRoutingScope(config, target)
    expect(performance.now() - started).toBeLessThan(50)
    expect(projected.recipes).toBe(config.recipes)
    expect(projected.decisions).toHaveLength(6)
    expect(projected.decisions).not.toBe(scopes[200].routing.decisions)
    ;(projected.decisions as unknown[]).pop()
    expect(scopes[200].routing.decisions).toHaveLength(6)
  })
})
