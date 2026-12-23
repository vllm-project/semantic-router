import type {
  RecipeSetupActivateResponse,
  RecipeSetupBindRequest,
  RecipeSetupConnectInfo,
  RecipeSetupConnectionRequest,
  RecipeSetupConnectionResponse,
  RecipeSetupPreview,
  RecipeSetupView,
  SetupHarness,
  SetupReadiness,
} from '../types/recipeSetup'

/** An error the recipe setup API answered; readiness is set when activation was refused. */
export class RecipeSetupError extends Error {
  readonly code: string
  readonly status: number
  readonly readiness?: SetupReadiness

  constructor(message: string, code: string, status: number, readiness?: SetupReadiness) {
    super(message)
    this.name = 'RecipeSetupError'
    this.code = code
    this.status = status
    this.readiness = readiness
  }
}

async function read<T>(response: Response): Promise<T> {
  const body = await response.text()
  let parsed: unknown = null
  try {
    parsed = body ? JSON.parse(body) : null
  } catch {
    parsed = null
  }
  if (!response.ok) {
    const error = (parsed ?? {}) as { error?: string; message?: string; readiness?: SetupReadiness }
    throw new RecipeSetupError(
      error.message || body || `HTTP ${response.status}`,
      error.error || 'request_failed',
      response.status,
      error.readiness,
    )
  }
  return parsed as T
}

function post<T>(path: string, body: unknown = {}): Promise<T> {
  return fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }).then((response) => read<T>(response))
}

export const getRecipeSetup = (signal?: AbortSignal) =>
  fetch('/api/setup/recipe', { signal }).then((response) => read<RecipeSetupView>(response))

export const setRecipeSetupStyle = (style: string) =>
  post<RecipeSetupView>('/api/setup/recipe/style', { style })

export const saveRecipeSetupConnection = (request: RecipeSetupConnectionRequest) =>
  post<RecipeSetupConnectionResponse>('/api/setup/recipe/connections', request)

export const removeRecipeSetupConnection = (id: string) =>
  post<RecipeSetupView>('/api/setup/recipe/connections/remove', { id })

export const refreshRecipeSetupModels = (id: string) =>
  post<RecipeSetupView>('/api/setup/recipe/connections/models', { id })

export const bindRecipeSetupSlot = (request: RecipeSetupBindRequest) =>
  post<RecipeSetupView>('/api/setup/recipe/bind', request)

export const unbindRecipeSetupSlot = (slot: string) =>
  post<RecipeSetupView>('/api/setup/recipe/unbind', { slot })

export const testRecipeSetupModels = (slots: string[] = []) =>
  post<RecipeSetupView>('/api/setup/recipe/test', slots.length ? { slots } : {})

export const previewRecipeSetupRouting = (prompt: string) =>
  post<RecipeSetupPreview>('/api/setup/recipe/preview', { prompt })

export const activateRecipeSetup = () =>
  post<RecipeSetupActivateResponse>('/api/setup/recipe/activate')

export const getRecipeSetupConnect = () =>
  fetch('/api/setup/recipe/connect').then((response) => read<RecipeSetupConnectInfo>(response))

/** The harnesses the installed vllm-sr connects, as a recipe's setup lists them; no recipe needed. */
export const getSetupHarnesses = () =>
  fetch('/api/setup/harnesses').then((response) =>
    read<{ harnesses: SetupHarness[] | null }>(response),
  )
