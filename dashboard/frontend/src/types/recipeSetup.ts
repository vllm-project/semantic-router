// The recipe setup API's shapes (dashboard/backend/handlers/recipe_setup*.go,
// dashboard/backend/recipesetup).

export interface RecipeSetupSelection {
  recipe: string
  title?: string
  version: string
  style: string
  decision_model: string
  platform?: string
  hardware?: string
  harness?: string
  link?: string
  created_at?: string
}

export interface ModelFacts {
  display_name?: string
  context_window_size?: number
  max_output_tokens?: number
  capabilities?: string[]
  modalities?: { input?: string[]; output?: string[] }
}

export interface SetupRecommendation {
  model?: string
  display_name?: string
  provider?: string
  protocol?: string
  facts?: ModelFacts
  serve?: { hf_id?: string; port?: number; command?: string; link?: string }
}

export interface SetupNeeds {
  tools?: boolean
  image_input?: boolean
  context_window?: number
}

export interface SetupGroup {
  id: string
  kind: 'level' | 'pool'
  title: string
  positions: SetupRecommendation[]
  needs: SetupNeeds
}

export interface SetupStep {
  group: string
  effort?: string
  slots: string[]
  needs: SetupNeeds
}

export type SetupDecisionKind = 'fresh' | 'moves' | 'pool' | 'blocks'

export interface SetupDecision {
  name: string
  description?: string
  kind: SetupDecisionKind
  minimum?: number
  steps: SetupStep[]
}

export interface SetupHarness {
  id: string
  title: string
  tier: 'connect' | 'manual' | string
  command?: string
  check?: string
  undo?: string
  manual?: string
  docs?: string
}

export interface SetupDocument {
  schema: string
  recipe: {
    id: string
    title: string
    summary?: string
    description?: string
    version: string
    entrypoint: string
    model_names?: string[]
  }
  selection: RecipeSetupSelection
  styles: Array<{ id: string; title: string; summary?: string; deployment?: string }>
  groups: SetupGroup[]
  decisions: SetupDecision[]
  harnesses?: SetupHarness[]
}

export interface SetupConnection {
  id: string
  name: string
  provider: string
  provider_name: string
  base_url: string
  has_credential: boolean
  models?: string[]
  model_context?: Record<string, number>
  listed_at?: string
  list_error?: string
}

export interface SetupBinding {
  connection: string
  model: string
  catalog?: string
  api_format?: string
  facts: ModelFacts
  facts_from?: string
}

export interface ProbeOutcome {
  ok: boolean
  code?: string
  message?: string
}

export interface SetupTestResult {
  connection: string
  model: string
  api_format: string
  ok: boolean
  at: string
  latency_ms: number
  reply: ProbeOutcome
  tools?: ProbeOutcome
  image?: ProbeOutcome
}

export type PositionState = 'unbound' | 'untested' | 'failing' | 'lacks_capability' | 'live'

export interface PositionReadiness {
  slot: string
  state: PositionState
  binding?: SetupBinding
  missing?: string[]
  warnings?: string[]
  detail?: string
}

export interface GroupReadiness {
  id: string
  positions: PositionReadiness[]
  live: number
}

export type DecisionState =
  | 'ready'
  | 'exempt'
  | 'needs_model'
  | 'untested'
  | 'failing'
  | 'lacks_capability'

export interface StepReadiness {
  group: string
  effort?: string
  models?: string[]
  skipped?: boolean
}

export interface DecisionReadiness {
  name: string
  state: DecisionState
  live: number
  needed: number
  steps?: StepReadiness[]
  reason?: string
}

export interface SetupReadiness {
  ready: number
  total: number
  exempt: number
  can_activate: boolean
  groups: GroupReadiness[]
  decisions: DecisionReadiness[]
}

export interface RecipeSetupView {
  selection: RecipeSetupSelection
  style: string
  document: SetupDocument
  connections: SetupConnection[]
  bindings: Record<string, SetupBinding>
  tests: SetupTestResult[]
  readiness: SetupReadiness
}

export interface RecipeSetupConnectionResponse extends RecipeSetupView {
  connection: string
  auto_bound?: string[]
}

export interface RecipeSetupConnectionRequest {
  id?: string
  name: string
  provider: string
  base_url?: string
  api_key?: string
  clear_key?: boolean
}

export interface RecipeSetupBindRequest {
  slot: string
  connection: string
  model: string
  api_format?: string
  facts?: ModelFacts
}

export interface RoutingSignal {
  type: string
  name: string
  confidence: number
  reason?: string
}

export interface RecipeSetupPreview {
  decision?: string
  description?: string
  kind?: SetupDecisionKind
  steps?: SetupStep[]
  state?: DecisionReadiness
  signals: RoutingSignal[]
  why?: string[]
  recommended_models?: string[]
  fallback?: boolean
  latency_ms?: number
  error?: string
}

export interface RecipeSetupConnectInfo {
  recipe: string
  title: string
  model_names: string[]
  listener_port?: number
  public_base_url?: string
  public_requires_key?: boolean
  harnesses: SetupHarness[]
}

export interface RecipeSetupActivateResponse {
  status: string
  message?: string
  warnings?: Array<{ code?: string; field?: string; message: string }>
  readiness: SetupReadiness
  connect: RecipeSetupConnectInfo
}
