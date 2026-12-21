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
  /** Its id in the Router's agent signal. */
  router_id?: string
  level?: 'supported' | 'preview'
  command: string
  undo?: string
  launch?: string
  /** What the connect command writes. */
  note?: string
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

export interface ListedRecommendation {
  /** The id the source lists the model under. */
  model: string
  /** The positions the style recommends it for. */
  slots: string[]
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
  recommended?: ListedRecommendation[]
  not_listed?: string[]
  decision_models?: string[]
}

/** Whether a source lists a model: unknown while a source gave no list. */
export type Listing = 'listed' | 'not_listed' | 'unknown'

export interface RecommendationAvailability {
  listing: Listing
  on?: Array<{ connection: string; model: string }>
}

export type SuggestionFit = 'fits' | 'unknown' | 'small_context'

export interface ModelSuggestion {
  connection: string
  model: string
  catalog?: string
  fit: SuggestionFit
  facts?: ModelFacts
  recommended?: boolean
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
  reply_model?: string
  selected_model?: string
}

export type PositionState =
  | 'unbound'
  | 'untested'
  | 'failing'
  | 'lacks_capability'
  | 'not_on_source'
  | 'live'

export interface PositionReadiness {
  slot: string
  state: PositionState
  binding?: SetupBinding
  missing?: string[]
  warnings?: string[]
  detail?: string
  listing?: Listing
  answered_by?: string
  note?: string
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
  | 'not_on_source'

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
  single_model?: boolean
  steps?: StepReadiness[]
  reason?: string
}

export interface SetupReadiness {
  ready: number
  total: number
  exempt: number
  can_activate: boolean
  single_model?: number
  groups: GroupReadiness[]
  decisions: DecisionReadiness[]
  /** The names activation publishes the recipe under. */
  published?: string[]
  /** Names a live model takes, which the recipe is published without. */
  name_clashes?: Array<{ name: string; connection: string; model: string }>
  blocker?: string
}

export interface RecipeSetupView {
  selection: RecipeSetupSelection
  style: string
  document: SetupDocument
  connections: SetupConnection[]
  bindings: Record<string, SetupBinding>
  tests: SetupTestResult[]
  readiness: SetupReadiness
  /** By slot: where its recommended model is listed. */
  recommendations?: Record<string, RecommendationAvailability>
  /** By group: listed models that can replace its recommendations. */
  suggestions?: Record<string, ModelSuggestion[]>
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
  slot?: string
  /** Several slots bound to the same model at once. */
  slots?: string[]
  connection: string
  model: string
  api_format?: string
  facts?: ModelFacts
}

export interface RoutingSignal {
  type: string
  name: string
  confidence: number
  /** False when the signal matched without reporting a confidence. */
  confidenceAvailable?: boolean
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
