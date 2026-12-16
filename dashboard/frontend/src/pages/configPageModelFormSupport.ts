import { BACKEND_ENGINES, PROVIDER_LB_POLICIES } from './configPageSupport'
import type {
  BackendEngine,
  BackendMetrics,
  BackendRefAuth,
  BackendRefEntry,
  BackendRefTLS,
  ConfigData,
  LoRAAdapter,
  EvaluationRecordConfig,
  ModelPricing,
  ModelReasoningConfig,
  NormalizedModel,
  ProviderReliability,
  ProviderLBPolicy,
} from './configPageSupport'

export function normalizeModelLoras(value: unknown): LoRAAdapter[] {
  if (!Array.isArray(value)) return []

  return value
    .filter(
      (entry): entry is Record<string, unknown> =>
        Boolean(entry) && typeof entry === 'object' && !Array.isArray(entry),
    )
    .map((entry) => ({
      name: typeof entry.name === 'string' ? entry.name.trim() : '',
      description:
        typeof entry.description === 'string' && entry.description.trim()
          ? entry.description.trim()
          : undefined,
    }))
    .filter((entry) => entry.name)
}

function stringMap(value: unknown): Record<string, string> | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined
  return Object.fromEntries(
    Object.entries(value as Record<string, unknown>)
      .filter(([, nestedValue]) => typeof nestedValue === 'string')
      .map(([key, nestedValue]) => [key, nestedValue as string]),
  )
}

function backendRefAuth(value: unknown): BackendRefAuth | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined
  const entry = value as Record<string, unknown>
  const auth: BackendRefAuth = {}
  if (entry.credential === 'delegated' || entry.credential === 'caller')
    auth.credential = entry.credential
  if (typeof entry.header === 'string' && entry.header.trim()) auth.header = entry.header.trim()
  // Presence is semantic: an explicit empty prefix sends the bare key instead
  // of the provider's catalog default.
  if (typeof entry.prefix === 'string') auth.prefix = entry.prefix.trim()
  if (typeof entry.api_key_env === 'string' && entry.api_key_env.trim())
    auth.api_key_env = entry.api_key_env.trim()
  if (typeof entry.api_key_file === 'string' && entry.api_key_file.trim())
    auth.api_key_file = entry.api_key_file.trim()
  return auth
}

function backendRefTLS(value: unknown): BackendRefTLS | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined
  const entry = value as Record<string, unknown>
  const tls: BackendRefTLS = {}
  for (const field of ['ca_file', 'server_name', 'cert_file', 'key_file'] as const) {
    const fieldValue = entry[field]
    if (typeof fieldValue === 'string' && fieldValue.trim()) tls[field] = fieldValue.trim()
  }
  return Object.keys(tls).length > 0 ? tls : undefined
}

export function normalizeModelBackendRefs(value: unknown): BackendRefEntry[] {
  if (!Array.isArray(value)) return []

  return value
    .filter(
      (entry): entry is Record<string, unknown> =>
        Boolean(entry) && typeof entry === 'object' && !Array.isArray(entry),
    )
    .map((entry) => {
      const normalized: BackendRefEntry = {}
      if (typeof entry.name === 'string' && entry.name.trim()) normalized.name = entry.name.trim()
      if (typeof entry.endpoint === 'string' && entry.endpoint.trim())
        normalized.endpoint = entry.endpoint.trim()
      if (entry.protocol === 'https') normalized.protocol = 'https'
      else if (entry.protocol === 'http') normalized.protocol = 'http'
      if (typeof entry.weight === 'number' && Number.isFinite(entry.weight))
        normalized.weight = entry.weight
      if (typeof entry.provider === 'string' && entry.provider.trim())
        normalized.provider = entry.provider.trim()
      const headers = stringMap(entry.headers)
      if (headers) normalized.headers = headers
      const auth = backendRefAuth(entry.auth)
      if (auth) normalized.auth = auth
      if (typeof entry.api_version === 'string' && entry.api_version.trim())
        normalized.api_version = entry.api_version.trim()
      if (typeof entry.chat_path === 'string' && entry.chat_path.trim())
        normalized.chat_path = entry.chat_path.trim()
      if (typeof entry.api_key === 'string' && entry.api_key.trim())
        normalized.api_key = entry.api_key.trim()
      const tls = backendRefTLS(entry.tls)
      if (tls) normalized.tls = tls
      const engine = normalizeBackendEngine(entry.engine)
      if (engine) normalized.engine = engine
      const metrics = normalizeBackendMetrics(entry.metrics)
      if (metrics) normalized.metrics = metrics
      if (typeof entry.reasoning_transport === 'string' && entry.reasoning_transport.trim())
        normalized.reasoning_transport = entry.reasoning_transport.trim()
      return normalized
    })
}

function normalizeBackendEngine(value: unknown): BackendEngine | undefined {
  const engine = typeof value === 'string' ? value.trim() : ''
  return (BACKEND_ENGINES as readonly string[]).includes(engine)
    ? (engine as BackendEngine)
    : undefined
}

// Metrics are carried through edits unchanged so a model save never drops a
// custom metrics port or path the editor does not show.
function normalizeBackendMetrics(value: unknown): BackendMetrics | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined
  const raw = value as Record<string, unknown>
  const metrics: BackendMetrics = {}
  if (typeof raw.port === 'number' && Number.isInteger(raw.port) && raw.port > 0)
    metrics.port = raw.port
  if (typeof raw.path === 'string' && raw.path.trim()) metrics.path = raw.path.trim()
  return Object.keys(metrics).length > 0 ? metrics : undefined
}

export function normalizeEvaluationRecords(value: unknown): EvaluationRecordConfig[] {
  if (!Array.isArray(value)) return []

  return value
    .filter(
      (entry): entry is Record<string, unknown> =>
        Boolean(entry) && typeof entry === 'object' && !Array.isArray(entry),
    )
    .map((entry) => {
      const metrics =
        entry.metrics && typeof entry.metrics === 'object' && !Array.isArray(entry.metrics)
          ? Object.fromEntries(
              Object.entries(entry.metrics as Record<string, unknown>)
                .filter(
                  ([, metric]) =>
                    (typeof metric === 'number' && Number.isFinite(metric)) ||
                    (typeof metric === 'string' &&
                      metric.trim() !== '' &&
                      Number.isFinite(Number(metric))),
                )
                .map(([key, metric]) => [key.trim(), Number(metric)] as const)
                .filter(([key]) => key.length > 0),
            )
          : {}
      const metadata =
        entry.metadata && typeof entry.metadata === 'object' && !Array.isArray(entry.metadata)
          ? Object.fromEntries(
              Object.entries(entry.metadata as Record<string, unknown>)
                .filter(
                  ([key, item]) =>
                    Boolean(key.trim()) &&
                    (typeof item === 'string' ||
                      typeof item === 'number' ||
                      typeof item === 'boolean' ||
                      item === null),
                )
                .map(
                  ([key, item]) => [key.trim(), item as string | number | boolean | null] as const,
                ),
            )
          : undefined
      return {
        model: typeof entry.model === 'string' ? entry.model.trim() : '',
        benchmark: typeof entry.benchmark === 'string' ? entry.benchmark.trim() : '',
        benchmark_profile:
          typeof entry.benchmark_profile === 'string' && entry.benchmark_profile.trim()
            ? entry.benchmark_profile.trim()
            : undefined,
        reasoning_effort:
          typeof entry.reasoning_effort === 'string' && entry.reasoning_effort.trim()
            ? entry.reasoning_effort.trim()
            : undefined,
        metrics,
        source:
          typeof entry.source === 'string' && entry.source.trim() ? entry.source.trim() : undefined,
        measured_at:
          typeof entry.measured_at === 'string' && entry.measured_at.trim()
            ? entry.measured_at.trim()
            : undefined,
        metadata: metadata && Object.keys(metadata).length > 0 ? metadata : undefined,
      }
    })
    .filter((entry) => entry.model && entry.benchmark && Object.keys(entry.metrics).length > 0)
}

export function modelReasoningFormData(reasoning?: ModelReasoningConfig): Record<string, string> {
  return {
    reasoning_family: reasoning?.family || '',
    reasoning_type: reasoning?.type || '',
    reasoning_parameter: reasoning?.parameter || '',
    reasoning_activation_parameter: reasoning?.activation_parameter || '',
    reasoning_effort_flags: Object.entries(reasoning?.effort_flags ?? {})
      .map(([effort, parameter]) => `${effort}=${parameter}`)
      .join(', '),
    reasoning_levels: reasoning?.levels?.join(', ') || '',
    reasoning_default: reasoning?.default || '',
    reasoning_modes: reasoning?.modes?.join(', ') || '',
    reasoning_default_mode: reasoning?.default_mode || '',
    reasoning_disabled: reasoning?.disabled || '',
  }
}

function normalizeReasoning(data: Record<string, unknown>): ModelReasoningConfig | undefined {
  const family = typeof data.reasoning_family === 'string' ? data.reasoning_family.trim() : ''
  const type = typeof data.reasoning_type === 'string' ? data.reasoning_type.trim() : ''
  const parameter =
    typeof data.reasoning_parameter === 'string' ? data.reasoning_parameter.trim() : ''
  const activationParameter =
    typeof data.reasoning_activation_parameter === 'string'
      ? data.reasoning_activation_parameter.trim()
      : ''
  const effortFlags = parseReasoningEffortFlags(data.reasoning_effort_flags)
  const levels =
    typeof data.reasoning_levels === 'string'
      ? data.reasoning_levels
          .split(',')
          .map((level) => level.trim())
          .filter(Boolean)
      : []
  const defaultLevel =
    typeof data.reasoning_default === 'string' ? data.reasoning_default.trim() : ''
  const modes =
    typeof data.reasoning_modes === 'string'
      ? data.reasoning_modes
          .split(',')
          .map((mode) => mode.trim())
          .filter((mode): mode is 'enabled' | 'disabled' | 'adaptive' =>
            ['enabled', 'disabled', 'adaptive'].includes(mode),
          )
      : []
  const defaultMode =
    typeof data.reasoning_default_mode === 'string'
      ? (data.reasoning_default_mode.trim() as 'enabled' | 'disabled' | 'adaptive')
      : ''
  const disabledLevel =
    typeof data.reasoning_disabled === 'string' ? data.reasoning_disabled.trim() : ''
  if (family) return { family }
  if (
    !type &&
    !parameter &&
    !activationParameter &&
    Object.keys(effortFlags).length === 0 &&
    levels.length === 0 &&
    !defaultLevel &&
    modes.length === 0 &&
    !defaultMode &&
    !disabledLevel
  ) {
    return undefined
  }
  return {
    type,
    parameter,
    activation_parameter: activationParameter || undefined,
    effort_flags: Object.keys(effortFlags).length > 0 ? effortFlags : undefined,
    levels: levels.length > 0 ? levels : undefined,
    default: defaultLevel || undefined,
    modes: modes.length > 0 ? modes : undefined,
    default_mode: defaultMode || undefined,
    disabled: disabledLevel || undefined,
  }
}

function parseReasoningEffortFlags(value: unknown): Record<string, string> {
  if (typeof value !== 'string') return {}
  return Object.fromEntries(
    value
      .split(',')
      .map((entry) => entry.split('=', 2).map((part) => part.trim()))
      .filter(
        (entry): entry is [string, string] => entry.length === 2 && Boolean(entry[0] && entry[1]),
      ),
  )
}

export function normalizeModelStringMap(value: unknown): Record<string, string> | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined

  const entries = Object.entries(value as Record<string, unknown>)
    .filter(([key, item]) => key.trim() && typeof item === 'string' && item.trim())
    .map(([key, item]) => [key.trim(), (item as string).trim()])
  return entries.length > 0 ? Object.fromEntries(entries) : undefined
}

export function normalizeModelPricing(value: unknown): ModelPricing | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined

  const pricing = value as Record<string, unknown>
  const normalized: ModelPricing = {}
  if (typeof pricing.currency === 'string' && pricing.currency.trim())
    normalized.currency = pricing.currency.trim()
  if (typeof pricing.prompt_per_1m === 'number' && Number.isFinite(pricing.prompt_per_1m))
    normalized.prompt_per_1m = pricing.prompt_per_1m
  if (
    typeof pricing.cached_input_per_1m === 'number' &&
    Number.isFinite(pricing.cached_input_per_1m)
  ) {
    normalized.cached_input_per_1m = pricing.cached_input_per_1m
  }
  if (
    typeof pricing.cache_write_per_1m === 'number' &&
    Number.isFinite(pricing.cache_write_per_1m)
  ) {
    normalized.cache_write_per_1m = pricing.cache_write_per_1m
  }
  if (
    typeof pricing.cache_write_1h_per_1m === 'number' &&
    Number.isFinite(pricing.cache_write_1h_per_1m)
  ) {
    normalized.cache_write_1h_per_1m = pricing.cache_write_1h_per_1m
  }
  if (typeof pricing.completion_per_1m === 'number' && Number.isFinite(pricing.completion_per_1m))
    normalized.completion_per_1m = pricing.completion_per_1m
  const hasRate = [
    normalized.prompt_per_1m,
    normalized.cached_input_per_1m,
    normalized.cache_write_per_1m,
    normalized.cache_write_1h_per_1m,
    normalized.completion_per_1m,
  ].some((rate) => typeof rate === 'number')
  if (hasRate && !normalized.currency) normalized.currency = 'USD'
  return Object.keys(normalized).length > 0 ? normalized : undefined
}

export function normalizeModelReliability(value: unknown): ProviderReliability | undefined {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined

  const source = value as Record<string, unknown>
  const normalized: ProviderReliability = {}
  const stringFields = [
    'retry_on',
    'base_ejection_time',
    'health_check_path',
    'health_check_interval',
    'health_check_timeout',
    'connect_timeout',
    'total_timeout',
    'idle_timeout',
    'per_try_timeout',
    'first_byte_timeout',
    'retry_back_off_base',
    'retry_back_off_max',
    'retry_after_max',
  ] as const
  const numberFields = [
    'retry_count',
    'consecutive_5xx',
    'max_ejection_percent',
    'retry_budget_percent',
    'retry_budget_min_concurrency',
  ] as const

  const policy = typeof source.lb_policy === 'string' ? source.lb_policy.trim() : ''
  if ((PROVIDER_LB_POLICIES as readonly string[]).includes(policy)) {
    normalized.lb_policy = policy as ProviderLBPolicy
  }
  for (const field of stringFields) {
    if (typeof source[field] === 'string' && source[field].trim()) {
      normalized[field] = source[field].trim()
    }
  }
  for (const field of numberFields) {
    if (typeof source[field] === 'number' && Number.isFinite(source[field])) {
      normalized[field] = source[field]
    }
  }
  const statusCodes = source.retriable_status_codes
  if (Array.isArray(statusCodes)) {
    const codes = statusCodes.filter((code): code is number => Number.isInteger(code))
    if (codes.length > 0) normalized.retriable_status_codes = codes
  }
  return Object.keys(normalized).length > 0 ? normalized : undefined
}

export function buildProviderModelPayload(
  name: string,
  data: Record<string, unknown>,
  existingModel?: NonNullable<NonNullable<ConfigData['providers']>['models']>[number],
) {
  const catalog =
    typeof data.catalog === 'string' ? data.catalog.trim() || undefined : existingModel?.catalog
  const explicitProviderModelID =
    typeof data.provider_model_id === 'string' && data.provider_model_id.trim()
      ? data.provider_model_id.trim()
      : undefined
  // A deployment-bound native alias has no upstream model identity of its own.
  const fallbackProviderModelID =
    catalog || existingModel?.deployment ? undefined : existingModel?.provider_model_id || name
  return {
    name,
    catalog,
    reasoning: catalog ? undefined : normalizeReasoning(data),
    provider_model_id: explicitProviderModelID || fallbackProviderModelID,
    api_format:
      typeof data.api_format === 'string' && data.api_format.trim()
        ? data.api_format.trim()
        : undefined,
    external_model_ids: normalizeModelStringMap(data.external_model_ids),
    backend_refs: normalizeModelBackendRefs(data.backend_refs),
    pricing: normalizeModelPricing(data.pricing),
    reliability: normalizeModelReliability(data.reliability),
  }
}

export function effectiveModelCardFormData(model: NormalizedModel): Record<string, unknown> {
  return {
    param_size: model.param_size ?? '',
    context_window_size: model.context_window_size ?? '',
    description: model.description ?? '',
    capabilities: model.capabilities ?? [],
    input_modalities: model.modalities?.input ?? [],
    output_modalities: model.modalities?.output ?? [],
    loras: model.loras ?? [],
    tags: model.tags ?? [],
  }
}

// Selecting a catalog model replaces the hidden custom reasoning form. Do not
// submit stale custom controls that the user can no longer see or edit.
export function modelFormDataForSave(data: Record<string, unknown>): Record<string, unknown> {
  if (typeof data.catalog !== 'string' || !data.catalog.trim()) return data
  return { ...data, ...modelReasoningFormData() }
}
