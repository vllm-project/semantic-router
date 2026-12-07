import {
  ALGORITHM_TYPES,
  getAlgorithmFieldSchema,
  isExecutorAlgorithm,
  type AlgorithmType,
} from '../lib/dslAlgorithmSchemas'

type AlgorithmRecord = Record<string, unknown>

// Settings written beside `type`; everything else nests under the type key.
const SHARED_FIELDS = ['minimum_candidates', 'budget', 'on_error'] as const

function asRecord(value: unknown): AlgorithmRecord {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as AlgorithmRecord)
    : {}
}

export function algorithmType(value: unknown): AlgorithmType {
  const type = asRecord(value).type
  return ALGORITHM_TYPES.includes(type as AlgorithmType) ? (type as AlgorithmType) : 'static'
}

function editsPayloadAsOneField(type: AlgorithmType): boolean {
  return getAlgorithmFieldSchema(type).some(({ key }) => key === type)
}

export function algorithmFields(value: unknown): AlgorithmRecord {
  const algorithm = asRecord(value)
  const type = algorithmType(algorithm)
  const fields: AlgorithmRecord = editsPayloadAsOneField(type)
    ? algorithm[type] === undefined
      ? {}
      : { [type]: algorithm[type] }
    : { ...asRecord(algorithm[type]) }
  for (const key of SHARED_FIELDS) {
    if (algorithm[key] !== undefined) fields[key] = algorithm[key]
  }
  return fields
}

/** Seeded fields when the user picks an algorithm type in the decision editor. */
export function defaultAlgorithmFields(type: AlgorithmType): AlgorithmRecord {
  if (type !== 'multi_factor') return {}
  return {
    runtime_metrics: {
      type: 'vllm_router',
      endpoint: 'http://router-gateway:8000',
      timeout_millis: 500,
      refresh_millis: 1500,
      on_error: 'fail',
    },
    objective: {
      strategy: 'utility',
      value_per_success: 0.01,
    },
    estimates: {
      mode: 'apply',
      timeout_ms: 2500,
    },
    weights: {
      quality: 0.4,
      latency: 0.2,
      cost: 0.2,
      load: 0.2,
    },
    latency_percentile: 95,
    on_no_candidates: 'fail',
  }
}

export function mergeAlgorithmFields(
  existing: unknown,
  type: AlgorithmType,
  fields: AlgorithmRecord,
): AlgorithmRecord {
  const next: AlgorithmRecord = { ...asRecord(existing), type }
  for (const algorithmTypeName of ALGORITHM_TYPES) delete next[algorithmTypeName]
  const settings: AlgorithmRecord = { ...fields }
  for (const key of SHARED_FIELDS) {
    delete next[key]
    delete settings[key]
    const value = fields[key]
    if (value === undefined || value === '') continue
    if (key === 'minimum_candidates' || isExecutorAlgorithm(type)) next[key] = value
  }
  const payload = editsPayloadAsOneField(type) ? asRecord(settings[type]) : settings
  if (Object.keys(payload).length > 0) next[type] = payload
  return next
}
