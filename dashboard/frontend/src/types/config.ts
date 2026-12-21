/**
 * Configuration types for vLLM Semantic Router Dashboard
 *
 * Public config uses the canonical v0.5 layout:
 *   version / listeners / providers / global / recipes / entrypoints
 */

// =============================================================================
// PROVIDERS - Model and endpoint configuration
// =============================================================================

export interface ProviderEndpoint {
  name: string
  weight: number
  endpoint: string // e.g., "host.docker.internal:8000" or "https://api.openai.com/v1"
  protocol: 'http' | 'https'
  provider?: string
  api_key?: string
  auth?: { header?: string; prefix?: string; api_key_env?: string }
  headers?: Record<string, string>
}

export interface ProviderModel {
  name: string // e.g., "openai/gpt-oss-120b"
  catalog?: string
  reasoning?: ReasoningConfig
  provider_model_id?: string
  backend_refs?: ProviderEndpoint[]
  endpoints?: ProviderEndpoint[]
  access_key?: string
  // An API name; openai and anthropic are accepted as aliases of
  // chat_completions and messages, which the Dashboard writes.
  api_format?: APIName | APIAlias
  // The version of that API the backends speak, one of its schema IDs.
  schema?: string
  external_model_ids?: Record<string, string>
  pricing?: {
    currency?: string
    prompt_per_1m?: number
    cached_input_per_1m?: number
    cache_write_per_1m?: number
    cache_write_1h_per_1m?: number
    completion_per_1m?: number
  }
  reliability?: {
    lb_policy?: 'round_robin' | 'least_request'
    retry_count?: number
    retry_on?: string
    consecutive_5xx?: number
    base_ejection_time?: string
    max_ejection_percent?: number
    health_check_path?: string
    health_check_interval?: string
    health_check_timeout?: string
    connect_timeout?: string
    total_timeout?: string
    idle_timeout?: string
    per_try_timeout?: string
    first_byte_timeout?: string
    retriable_status_codes?: number[]
    retry_back_off_base?: string
    retry_back_off_max?: string
    retry_after_max?: string
    retry_budget_percent?: number
    retry_budget_min_concurrency?: number
  }
}

export interface ReasoningFamily {
  type:
    | 'reasoning_effort'
    | 'reasoning_mode'
    | 'chat_template_kwargs'
    | 'top_level_reasoning_effort'
  parameter: string // e.g., "reasoning_effort", "enable_thinking"
  activation_parameter?: string
  effort_flags?: Record<string, string>
  levels?: string[]
  default?: string
  modes?: Array<'enabled' | 'disabled' | 'adaptive'>
  default_mode?: 'enabled' | 'disabled' | 'adaptive'
  disabled?: string
}

export interface ReasoningConfig extends Partial<ReasoningFamily> {
  family?: string
}

// =============================================================================
// SIGNALS - Classification signals for routing
// =============================================================================

export interface NumericPredicate {
  gt?: number
  gte?: number
  lt?: number
  lte?: number
}

export interface SystemOneOption {
  key: string
  description?: string
}

export interface SystemOneInput {
  history?: boolean
  // only the last N earlier user instructions; reads history on its own
  history_turns?: number
  previous_turns?: number
  recent_tool_calls?: number
  task_tool_calls?: number
  tool_failure_review?: boolean
  tool_failure_probe?: 'initial' | 'retry'
  active_tool_failures?: boolean
  answer?: boolean
  context?: boolean
  tool_results?: boolean
  image?: boolean
  audio?: boolean
  video?: boolean
  // false leaves the current user turn out: the rule reads only the history or tool results it names
  request?: boolean
  // text sends a multi-part state as one labelled plain text, for deployments that take only text states
  render?: 'parts' | 'text'
  // caps, tail-first, each conversation-sized part the rule reads
  max_state_bytes?: number
}

export interface SystemOneSignal {
  name: string
  description?: string
  deployment: string
  question: {
    type: 'choice' | 'noul' | 'score' | 'set' | 'span'
    instructions: string
    choices?: SystemOneOption[]
    levels?: string[]
    labels?: SystemOneOption[]
    threshold?: number
    head?: 'router' | 'broad'
  }
  labels?: string[]
  ignore_labels?: string[]
  predicate?: NumericPredicate
  stage?: 'request' | 'response'
  input?: SystemOneInput
  coverage?: 'truncate' | 'full'
  on_unscanned?: 'best_effort' | 'match' | 'no_match' | 'unknown'
  timeout_ms?: number
}

export interface SafetySignal {
  name: string
  description?: string
  /** The deployment that answers this rule; without one, its binding or the decision model does. */
  deployment?: string
  /** Harm categories the rule matches; without labels it asks whether the content is harmful. */
  labels?: string[]
  predicate?: NumericPredicate
  stage?: 'request' | 'response'
  timeout_ms?: number
}

// =============================================================================
// LISTENERS - Network configuration
// =============================================================================

export type APIName =
  | 'chat_completions'
  | 'responses'
  | 'messages'
  | 'images'
  | 'speech'
  | 'systemone'
export type APIAlias = 'openai' | 'anthropic'

// One API a listener serves: its schema (systemone only), the models it
// accepts and its settings.
export interface ListenerAPI {
  schema?: 'vllm-sr/5.0' | 'vllm-sr/4.0'
  models?: string[]
  max_deadline_ms?: number
  // systemone only: what the vSR agent plugins pointed at the listener do.
  vsr?: VSRProfile
}

// The vSR agent plugins' profile a systemone listener serves. A field left
// out keeps the plugin's own option.
export interface VSRProfile {
  // Hide personal data in tool output before the agent reads it.
  redact?: boolean
  // Mark text in tool output that gives the agent orders.
  shield?: boolean
  // Hold a destructive command for the person to approve.
  guard?: boolean
  // Compare the agent's answer with what it read.
  check?: boolean
  // Raise the next turn's model or effort after a pushback.
  escalate?: boolean
  // Pick the model and effort of subagents.
  router?: boolean
  // Also pick the model and effort of the person's own turns.
  router_turns?: boolean
  // How far the router may go down: quality never below the session's model,
  // balanced when the decision is sure, save whenever it answers clearly enough.
  router_goal?: 'quality' | 'balanced' | 'save'
  // Recipe rules guard and redact enforce besides their own checks.
  rules?: VSRRules
}

// One rule of the bound recipe an app enforces.
export interface VSRRule {
  type: 'keyword' | 'systemone'
  name: string
  // required: a command waits for the person and an output is withheld when
  // the rule cannot be checked; advisory (the default): it goes unchecked.
  enforce?: 'required' | 'advisory'
}

// Rules of one recipe the vSR agent plugins enforce, evaluated by the Router.
export interface VSRRules {
  recipe: string
  guard?: VSRRule[]
  redact?: VSRRule[]
}

export interface ListenerTLS {
  cert_file: string
  key_file: string
}

export interface ListenerIdentity {
  trust_headers?: boolean
  trusted_peers?: string[]
}

export interface Listener {
  name: string
  address: string
  port: number
  timeout?: string
  api_keys?: string[]
  // Owner-only files that each hold one more client key, which a save
  // writes in place of a literal api_keys entry.
  api_key_files?: string[]
  // The APIs the listener serves, by API name (or alias); omitted, the four
  // LLM APIs and not systemone.
  apis?: Partial<Record<APIName | APIAlias, ListenerAPI>>
  tls?: ListenerTLS
  identity?: ListenerIdentity
}
export interface EntrypointClientAuth {
  type: string
  api_key_envs: string[]
}
