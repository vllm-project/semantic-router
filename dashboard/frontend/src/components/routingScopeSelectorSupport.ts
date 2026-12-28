import { countSignalsInProfile, type RoutingScope } from '../utils/routingScopes'
import type { RecipeOption } from './recipePickerSupport'

const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? '' : 's'}`

/** What a recipe routes with, such as "14 decisions · 18 signals". */
export function routingScopeSummary(scope: RoutingScope): string {
  const decisions = Array.isArray(scope.routing?.decisions) ? scope.routing.decisions.length : 0
  const signals = countSignalsInProfile(scope.routing).total
  return `${plural(decisions, 'decision')} · ${plural(signals, 'signal')}`
}

/** The trigger's hover text: the recipe's public model names, else what it is for. */
export function routingScopeDetail(scope: RoutingScope): string {
  return scope.entrypointModelNames.length > 0
    ? scope.entrypointModelNames.join(', ')
    : scope.description || 'Top-level automatic routing'
}

/** A routing scope as a picker option: grouped by whether a public model name reaches it. */
export function routingScopeOption(scope: RoutingScope): RecipeOption {
  const publicModels = scope.entrypointModelNames.length
  return {
    id: scope.id,
    label: scope.label,
    detail: [
      routingScopeSummary(scope),
      publicModels === 1
        ? scope.entrypointModelNames[0]
        : publicModels
          ? `${publicModels} public models`
          : '',
    ]
      .filter(Boolean)
      .join(' · '),
    title: routingScopeDetail(scope),
    keywords: [...scope.entrypointModelNames, scope.description ?? ''],
    group: scope.isDefault ? 'default' : publicModels ? 'public' : 'internal',
    mono: !scope.isDefault,
  }
}
