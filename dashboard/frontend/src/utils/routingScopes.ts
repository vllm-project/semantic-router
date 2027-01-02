export const DEFAULT_ROUTING_SCOPE_ID = 'default'

export interface RoutingProfileLike {
  model_bindings?: Record<string, unknown>
  signals?: Record<string, unknown>
  projections?: Record<string, unknown>
  decisions?: unknown[]
  strategy?: unknown
  [key: string]: unknown
}

export interface RoutingRecipeLike {
  name: string
  description?: string
  routing: RoutingProfileLike
}

export interface RoutingEntrypointTargetLike {
  recipe: string
  weight: number
}

export interface RoutingEntrypointLike {
  review_model?: string
  memory_model?: string
  allow_lossy_translation?: string[]
  reasoning_effort_policy?: 'always' | 'when_client_unset' | 'never'
  protection?: {
    identity?: { headers?: { session?: string; conversation?: string; agent?: string } }
  }
  api?: 'chat' | 'systemone'
  model_names: string[]
  recipe?: string
  targets?: RoutingEntrypointTargetLike[]
}

export function entrypointTargetRecipes(
  entrypoint: Pick<RoutingEntrypointLike, 'recipe' | 'targets'>,
): string[] {
  if (entrypoint.targets?.length) {
    return entrypoint.targets.map((target) => target.recipe).filter(Boolean)
  }
  return entrypoint.recipe ? [entrypoint.recipe] : []
}

export function entrypointPrimaryRecipe(
  entrypoint: Pick<RoutingEntrypointLike, 'recipe' | 'targets'>,
): string {
  return entrypointTargetRecipes(entrypoint)[0] ?? ''
}

export interface RoutingScopedConfigLike {
  routing?: RoutingProfileLike
  signals?: Record<string, unknown>
  projections?: Record<string, unknown>
  decisions?: unknown[]
  recipes?: RoutingRecipeLike[]
  entrypoints?: RoutingEntrypointLike[]
  [key: string]: unknown
}

export interface RoutingScope {
  id: string
  label: string
  description?: string
  entrypointModelNames: string[]
  routing: RoutingProfileLike
  isDefault: boolean
  source: 'routing' | 'recipe'
}

export interface ScopedRoutingValue<T> {
  scope: RoutingScope
  value: T
}

const cloneValue = <T>(value: T): T =>
  value === undefined ? value : (JSON.parse(JSON.stringify(value)) as T)

const arrayCount = (value: unknown): number => (Array.isArray(value) ? value.length : 0)

export function countSignalsInProfile(profile: RoutingProfileLike | undefined): {
  total: number
  byType: Record<string, number>
} {
  const byType: Record<string, number> = {}
  let total = 0
  for (const [type, value] of Object.entries(profile?.signals ?? {})) {
    const count = arrayCount(value)
    if (count === 0) continue
    byType[type] = count
    total += count
  }
  return { total, byType }
}

export function countProjectionsInProfile(profile: RoutingProfileLike | undefined): number {
  return Object.values(profile?.projections ?? {}).reduce<number>(
    (total, value) => total + (Array.isArray(value) ? value.length : value ? 1 : 0),
    0,
  )
}

export function hasRoutingProfileContent(profile: RoutingProfileLike | undefined): boolean {
  return (
    countSignalsInProfile(profile).total > 0 ||
    countProjectionsInProfile(profile) > 0 ||
    Object.keys(profile?.model_bindings ?? {}).length > 0 ||
    arrayCount(profile?.decisions) > 0
  )
}

function defaultRoutingProfile(config: RoutingScopedConfigLike): RoutingProfileLike {
  return {
    ...(config.routing ?? {}),
    signals: config.routing?.signals ?? config.signals,
    projections: config.routing?.projections ?? config.projections,
    decisions: config.routing?.decisions ?? config.decisions ?? [],
  }
}

// Read-only projection of the canonical Chat entrypoint default. Never save
// this derived row into authored configuration unless the user edits it.
export function effectiveChatEntrypoints(
  config: Pick<RoutingScopedConfigLike, 'entrypoints'>,
): RoutingEntrypointLike[] {
  const authored = (config.entrypoints ?? []).filter(
    (entrypoint) => !entrypoint.api || entrypoint.api === 'chat',
  )
  return authored.some((entrypoint) =>
    entrypointTargetRecipes(entrypoint).includes(DEFAULT_ROUTING_SCOPE_ID),
  )
    ? authored
    : [...authored, { model_names: ['vllm-sr/auto'], recipe: DEFAULT_ROUTING_SCOPE_ID }]
}

/** Each recipe's public model names, in entrypoint order, from one pass over the entrypoints. */
function entrypointNamesByRecipe(config: RoutingScopedConfigLike): Map<string, string[]> {
  const names = new Map<string, Set<string>>()
  for (const entrypoint of effectiveChatEntrypoints(config)) {
    const recipe = entrypointPrimaryRecipe(entrypoint)
    if (!recipe) continue
    const set = names.get(recipe) ?? new Set<string>()
    for (const name of entrypoint.model_names) {
      const trimmed = name.trim()
      if (trimmed) set.add(trimmed)
    }
    names.set(recipe, set)
  }
  return new Map([...names].map(([recipe, set]) => [recipe, [...set]]))
}

export function listRoutingScopes(config: RoutingScopedConfigLike | null): RoutingScope[] {
  if (!config) return []

  const recipes = config.recipes ?? []
  const explicitDefault = recipes.find((recipe) => recipe.name === DEFAULT_ROUTING_SCOPE_ID)
  const namedRecipes = recipes.filter((recipe) => recipe.name !== DEFAULT_ROUTING_SCOPE_ID)
  const defaultRouting = explicitDefault?.routing ?? defaultRoutingProfile(config)
  const namesByRecipe = entrypointNamesByRecipe(config)

  const scopes: RoutingScope[] = []
  scopes.push({
    id: DEFAULT_ROUTING_SCOPE_ID,
    label: 'Default routing',
    description: explicitDefault?.description ?? 'Top-level routing profile.',
    entrypointModelNames: namesByRecipe.get(DEFAULT_ROUTING_SCOPE_ID) ?? [],
    routing: defaultRouting,
    isDefault: true,
    source: explicitDefault ? 'recipe' : 'routing',
  })

  for (const recipe of namedRecipes) {
    const entrypointModelNames = namesByRecipe.get(recipe.name) ?? []
    scopes.push({
      id: recipe.name,
      label: recipe.name,
      description: recipe.description,
      entrypointModelNames,
      routing: recipe.routing,
      isDefault: false,
      source: 'recipe',
    })
  }
  return scopes
}

export function resolveRoutingScope(
  config: RoutingScopedConfigLike | null,
  scopeId?: string | null,
): RoutingScope | null {
  const scopes = listRoutingScopes(config)
  return (
    scopes.find((scope) => scope.id === scopeId) ??
    scopes.find((scope) => hasRoutingProfileContent(scope.routing)) ??
    scopes[0] ??
    null
  )
}

export function projectConfigForRoutingScope<T extends RoutingScopedConfigLike>(
  config: T,
  scopeId?: string | null,
): T {
  const scope = resolveRoutingScope(config, scopeId)
  if (!scope) return { ...config }

  // Only the selected scope is copied; recipes, providers and the rest stay shared with the authored config, which
  // editors clone before changing. Copying a fleet-sized config on every recipe switch would cost seconds.
  const routing = cloneValue(scope.routing)
  return {
    ...config,
    routing,
    signals: cloneValue(routing.signals),
    projections: cloneValue(routing.projections),
    decisions: cloneValue(routing.decisions ?? []),
  }
}

export function applyRoutingScopeProjection<T extends RoutingScopedConfigLike>(
  baseConfig: T,
  projectedConfig: T,
  scopeId?: string | null,
): T {
  const scope = resolveRoutingScope(baseConfig, scopeId)
  if (!scope) return cloneValue(projectedConfig)

  const next = cloneValue(baseConfig)
  const routing: RoutingProfileLike = {
    ...cloneValue(scope.routing),
    model_bindings: cloneValue(projectedConfig.routing?.model_bindings),
    signals: cloneValue(projectedConfig.signals ?? projectedConfig.routing?.signals),
    projections: cloneValue(projectedConfig.projections ?? projectedConfig.routing?.projections),
    decisions: cloneValue(projectedConfig.decisions ?? projectedConfig.routing?.decisions ?? []),
  }

  if (scope.source === 'routing') {
    next.routing = routing
    next.signals = cloneValue(routing.signals)
    next.projections = cloneValue(routing.projections)
    next.decisions = cloneValue(routing.decisions ?? [])
    return next
  }

  const recipe = next.recipes?.find((candidate) => candidate.name === scope.id)
  if (!recipe) {
    throw new Error(`Routing recipe "${scope.id}" no longer exists.`)
  }
  recipe.routing = routing
  return next
}

export function collectScopedDecisions<T = unknown>(
  config: RoutingScopedConfigLike | null,
): Array<ScopedRoutingValue<T>> {
  return listRoutingScopes(config).flatMap((scope) =>
    (scope.routing.decisions ?? []).map((decision) => ({
      scope,
      value: decision as T,
    })),
  )
}

export function countSignalsAcrossScopes(config: RoutingScopedConfigLike | null): {
  total: number
  byType: Record<string, number>
} {
  const byType: Record<string, number> = {}
  let total = 0
  for (const scope of listRoutingScopes(config)) {
    const counts = countSignalsInProfile(scope.routing)
    total += counts.total
    for (const [type, count] of Object.entries(counts.byType)) {
      byType[type] = (byType[type] ?? 0) + count
    }
  }
  return { total, byType }
}
