import { useDashboardObservation } from '../utils/useDashboardObservation'

export interface BuiltInRecipeDecision {
  name: string
  description: string
  algorithm: string | null
  minimum_candidates: number
}

export interface BuiltInRecipe {
  name: string
  description: string
  decisions: BuiltInRecipeDecision[]
}

export interface BuiltInRecipeBundle {
  name: string
  sha256: string
  recipes: BuiltInRecipe[]
}

export interface BuiltInRecipeCatalog {
  catalog_version: string
  bundles: BuiltInRecipeBundle[]
}

// Outlasts the Dashboard's 60-second budget for running the packaged CLI.
const BUILT_IN_RECIPES_TIMEOUT_MS = 90_000

export function useBuiltInRecipes() {
  return useDashboardObservation<BuiltInRecipeCatalog>('/api/recipes/builtin', {
    freshMs: Number.POSITIVE_INFINITY,
    pollMs: 0,
    timeoutMs: BUILT_IN_RECIPES_TIMEOUT_MS,
  })
}

const RECIPES_SITE = 'https://recipes.vllm-sr.ai'

/** `serve --recipe` starts a recipe in the Dashboard's recipe setup; `recipe export` writes its file. */
export function builtInRecipeSetup(recipe: string) {
  return {
    serve: `vllm-sr serve --recipe ${recipe}`,
    export: `vllm-sr recipe export ${recipe} --output config.yaml`,
    page: `${RECIPES_SITE}/r/${recipe}`,
  }
}
