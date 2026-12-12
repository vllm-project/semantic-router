import { useCallback, useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'

import type { ConfigData } from './configPageSupport'
import {
  applyRoutingScopeProjection,
  hasRoutingProfileContent,
  listRoutingScopes,
  projectConfigForRoutingScope,
  type RoutingScopedConfigLike,
} from '../utils/routingScopes'
import { lastExistingRecipe, readRecentRecipes, rememberRecipe } from '../utils/recentRecipes'

/**
 * The routing profile (recipe) a manager page edits. Pages that keep the
 * choice in the URL pass it in; others keep it locally. Without a choice the
 * page opens on the recipe chosen last in this browser, when it still exists.
 */
export function useRoutingScopeManager(
  config: ConfigData | null,
  controlledChoice?: string | null,
) {
  const routingScopes = useMemo(
    () => listRoutingScopes(config as ConfigData & RoutingScopedConfigLike),
    [config],
  )
  const [localChoice, setSelectedScopeId] = useState('')
  const [recentScopeIds, setRecentScopeIds] = useState(readRecentRecipes)
  const choice = controlledChoice ?? localChoice
  const selectedScopeId = useMemo(() => {
    const exists = (id: string) => routingScopes.some((scope) => scope.id === id)
    const wanted = choice || lastExistingRecipe(recentScopeIds, exists)
    return (
      (exists(wanted) ? wanted : undefined) ??
      routingScopes.find((scope) => hasRoutingProfileContent(scope.routing))?.id ??
      routingScopes[0]?.id ??
      ''
    )
  }, [choice, recentScopeIds, routingScopes])

  // Remember explicit choices only, so visiting a page does not reorder the list.
  useEffect(() => {
    if (choice && choice === selectedScopeId) {
      setRecentScopeIds((current) =>
        current[0] === choice ? current : rememberRecipe(choice, current),
      )
    }
  }, [choice, selectedScopeId])

  const scopedConfig = useMemo(
    () =>
      config
        ? projectConfigForRoutingScope(
            config as ConfigData & RoutingScopedConfigLike,
            selectedScopeId,
          )
        : null,
    [config, selectedScopeId],
  )

  const applyScopedConfig = useCallback(
    (projectedConfig: ConfigData): ConfigData => {
      if (!config) {
        throw new Error('Configuration not loaded yet.')
      }
      return applyRoutingScopeProjection(
        config as ConfigData & RoutingScopedConfigLike,
        projectedConfig as ConfigData & RoutingScopedConfigLike,
        selectedScopeId,
      )
    },
    [config, selectedScopeId],
  )

  return {
    applyScopedConfig,
    recentScopeIds,
    routingScopes,
    scopedConfig,
    selectedScope: routingScopes.find((scope) => scope.id === selectedScopeId),
    selectedScopeId,
    setSelectedScopeId,
  }
}

/** The recipe name a scope is saved under; the default scope edits the default recipe. */
export function routingScopeRecipeName(
  config: ConfigData | null,
  scopeId: string,
  isDefault: boolean,
): string {
  return isDefault ? config?.default_recipe?.name || 'default' : scopeId
}

/** Reads and patches the page's URL state, so drawers and tabs survive reloads and links. */
export function useRoutingPageParams() {
  const [params, setParams] = useSearchParams()
  const update = useCallback(
    (patch: Record<string, string | null | undefined>, options: { replace?: boolean } = {}) =>
      setParams(
        (current) => {
          const next = new URLSearchParams(current)
          for (const [key, value] of Object.entries(patch)) {
            if (value === null || value === undefined || value === '') next.delete(key)
            else next.set(key, value)
          }
          return next
        },
        { replace: options.replace ?? false },
      ),
    [setParams],
  )
  return { params, update }
}
