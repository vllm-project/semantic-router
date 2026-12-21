import { cloneConfigData } from './configPageCanonicalization'
import { DEFAULT_RECIPE_NAME, getRecipeByName } from './configPageEntrypointsRecipesSupport'
import type { ConfigData, DecisionConfig, DecisionModelRef } from './configPageSupport'

export type ModelAssignments = Record<string, string[]>

export interface MixtureRecipeChoice {
  name: string
}

/** A decision to assign. A minimum of 0 means it responds without calling a model. */
export interface MixtureDecision {
  name: string
  description?: string
  minimumCandidates: number
}

export function minimumCandidatesForDecision(decision: DecisionConfig): number {
  const value = decision.algorithm?.minimum_candidates
  return typeof value === 'number' && Number.isInteger(value) && value > 0 ? value : 1
}

export const mixtureRecipeKey = ({ name }: MixtureRecipeChoice): string => JSON.stringify([name])

export function resolveMixtureRecipe(
  config: ConfigData,
  choice: MixtureRecipeChoice | null,
): { description?: string; decisions: MixtureDecision[] } {
  if (!choice) return { decisions: [] }
  const recipe = getRecipeByName(config, choice.name)
  return {
    description: recipe?.description,
    decisions: (recipe?.routing.decisions ?? []).map((decision) => ({
      name: decision.name,
      description: decision.description,
      minimumCandidates: minimumCandidatesForDecision(decision),
    })),
  }
}

const newModelRef = (model: string): DecisionModelRef => ({ model, use_reasoning: false })

export function assignmentState(decisions: DecisionConfig[]): ModelAssignments {
  return Object.fromEntries(
    decisions.map((decision) => [
      decision.name,
      (decision.modelRefs ?? []).map((reference) => reference.model).filter(Boolean),
    ]),
  )
}

/** Models the chosen config recipe already assigns. */
export function recipeAssignments(
  config: ConfigData,
  choice: MixtureRecipeChoice | null,
): ModelAssignments {
  return choice
    ? assignmentState(getRecipeByName(config, choice.name)?.routing.decisions ?? [])
    : {}
}

export function assignDecisionModels(
  decisions: DecisionConfig[],
  assignments: ModelAssignments,
): DecisionConfig[] {
  return decisions.map((decision) => {
    const existing = new Map(
      (decision.modelRefs ?? []).map((reference) => [reference.model, reference]),
    )
    const modelRefs = (assignments[decision.name] ?? []).map((model) => ({
      ...(existing.get(model) ?? newModelRef(model)),
      model,
    }))
    return {
      ...decision,
      modelRefs,
      algorithm: materializeDynamicWorkflowPlanner(decision.algorithm, modelRefs),
    }
  })
}

function materializeDynamicWorkflowPlanner(
  algorithm: Record<string, unknown> | undefined,
  modelRefs: DecisionConfig['modelRefs'],
): Record<string, unknown> | undefined {
  if (algorithm?.type !== 'workflows') return algorithm
  const workflows = asRecord(algorithm.workflows)
  if (workflows?.mode !== 'dynamic') return algorithm
  const planner = asRecord(workflows.planner) ?? {}
  if (typeof planner.model === 'string' && planner.model.trim()) return algorithm
  const model = modelRefs.find((reference) => reference.model.trim())?.model
  if (!model) return algorithm
  return {
    ...algorithm,
    workflows: {
      ...workflows,
      planner: { ...planner, model },
    },
  }
}

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined
}

export function applyRecipeAssignments(
  config: ConfigData,
  recipeName: string,
  assignments: ModelAssignments,
): ConfigData {
  const next = cloneConfigData(config)
  if (recipeName === DEFAULT_RECIPE_NAME) {
    const explicitDefaultIndex = (next.recipes ?? []).findIndex(
      (recipe) => recipe.name === DEFAULT_RECIPE_NAME,
    )
    if (explicitDefaultIndex >= 0) {
      const recipes = [...(next.recipes ?? [])]
      const recipe = recipes[explicitDefaultIndex]
      recipes[explicitDefaultIndex] = {
        ...recipe,
        routing: {
          ...recipe.routing,
          decisions: assignDecisionModels(recipe.routing.decisions ?? [], assignments),
        },
      }
      next.recipes = recipes
      return next
    }
    next.routing = {
      ...(next.routing ?? {}),
      decisions: assignDecisionModels(next.routing?.decisions ?? next.decisions ?? [], assignments),
    }
    delete next.decisions
    return next
  }

  next.recipes = (next.recipes ?? []).map((recipe) =>
    recipe.name === recipeName
      ? {
          ...recipe,
          routing: {
            ...recipe.routing,
            decisions: assignDecisionModels(recipe.routing.decisions ?? [], assignments),
          },
        }
      : recipe,
  )
  return next
}
