import type { FieldSchema } from './dslSchemaTypes'
import {
  concreteRouterConfigSchema,
  mergeRouterFieldSchemas,
  routerConfigFieldsForRef,
} from './routerConfigSchema'

// Decision field schemas shared by the config managers and the Builder: the
// generated Router contract with presentation labels, options and hints.

const DECISION_IDENTITY_OVERRIDES: FieldSchema[] = [
  { key: 'name', label: 'Name', type: 'string', required: true, placeholder: 'my_route' },
  {
    key: 'description',
    label: 'Description',
    type: 'string',
    placeholder: 'What this decision routes',
  },
  {
    key: 'priority',
    label: 'Priority',
    type: 'number',
    min: 0,
    placeholder: '0',
    description: 'Higher priorities are evaluated first.',
  },
  {
    key: 'tier',
    label: 'Tier',
    type: 'number',
    min: 0,
    description: 'Optional decision tier used by tier-scoped learning and selection.',
  },
  {
    key: 'output_contract',
    label: 'Output Contract',
    type: 'string',
    description: 'Model-facing output instructions.',
  },
]
const identityKeys = new Set(DECISION_IDENTITY_OVERRIDES.map((field) => field.key))
export const DECISION_IDENTITY_SCHEMA = mergeRouterFieldSchemas(
  routerConfigFieldsForRef('#/$defs/Decision').filter((field) => identityKeys.has(field.key)),
  DECISION_IDENTITY_OVERRIDES,
)

const DECISION_MODEL_REF_OVERRIDES: FieldSchema[] = [
  { key: 'model', label: 'Model', type: 'string', required: true },
  { key: 'lora_name', label: 'LoRA Adapter', type: 'string', placeholder: 'Optional adapter name' },
  { key: 'weight', label: 'Weight', type: 'number', min: 0, placeholder: 'Optional weight' },
  { key: 'rung', label: 'Rung', type: 'number', min: 0, placeholder: 'Ladder rung for retention.move' },
  { key: 'use_reasoning', label: 'Use Reasoning', type: 'boolean' },
  {
    key: 'reasoning_description',
    label: 'Reasoning Description',
    type: 'string',
    placeholder: 'Optional operator note or reasoning hint',
  },
  {
    key: 'reasoning_mode',
    label: 'Thinking Mode',
    type: 'select',
    options: ['', 'enabled', 'disabled', 'adaptive'],
  },
  { key: 'reasoning_effort', label: 'Reasoning Effort', type: 'string' },
]
export const DECISION_MODEL_REF_SCHEMA = mergeRouterFieldSchemas(
  routerConfigFieldsForRef('#/$defs/ModelRef'),
  DECISION_MODEL_REF_OVERRIDES,
)

const ruleNode = concreteRouterConfigSchema('#/$defs/RuleNode')
/** The Router's policies for a signal that cannot be evaluated, from the rule schema. */
export const DECISION_RULE_ON_UNKNOWN_OPTIONS = (
  ruleNode.properties?.on_unknown?.enum ?? []
).filter((value): value is string => typeof value === 'string')
/** What a leaf condition does when its own evaluator fails. */
export const DECISION_RULE_ON_ERROR_OPTIONS = ['no_match', 'match'] as const
export const DECISION_RULE_OPERATORS = ['AND', 'OR', 'NOT'] as const

const DECISION_ACTION_OVERRIDES: FieldSchema[] = [
  { key: 'type', label: 'Type', type: 'select', options: ['route'], required: true },
  { key: 'destination', label: 'Destination Model', type: 'string', required: true },
]
export const DECISION_ACTION_SCHEMA = mergeRouterFieldSchemas(
  routerConfigFieldsForRef('#/$defs/DecisionAction'),
  DECISION_ACTION_OVERRIDES,
)

const DECISION_ADAPTATIONS_OVERRIDES: FieldSchema[] = [
  {
    key: 'mode',
    label: 'Decision Mode',
    type: 'select',
    options: ['', 'apply', 'observe', 'bypass'],
  },
  {
    key: 'adaptation',
    label: 'Learning Adaptation',
    type: 'object',
    fields: [
      { key: 'mode', label: 'Mode', type: 'select', options: ['', 'apply', 'observe', 'bypass'] },
      {
        key: 'candidate_set',
        label: 'Candidate Set',
        type: 'select',
        options: ['', 'decision', 'tier', 'global'],
      },
    ],
  },
  {
    key: 'protection',
    label: 'Switch Protection',
    type: 'object',
    fields: [
      { key: 'mode', label: 'Mode', type: 'select', options: ['', 'apply', 'observe', 'bypass'] },
      { key: 'stability_weight', label: 'Stability Weight', type: 'number', min: 0 },
      { key: 'switch_margin', label: 'Switch Margin', type: 'number', min: 0 },
    ],
  },
]
export const DECISION_ADAPTATIONS_SCHEMA = mergeRouterFieldSchemas(
  routerConfigFieldsForRef('#/$defs/DecisionAdaptationsConfig'),
  DECISION_ADAPTATIONS_OVERRIDES,
)

const NATIVE_ONLY = 'Applied per request by the standalone gateway only.'
const DECISION_RELIABILITY_OVERRIDES: FieldSchema[] = [
  {
    key: 'total_timeout',
    label: 'Total Timeout',
    type: 'string',
    placeholder: '600s',
    description: "Replaces the provider model's route timeout; 0s disables it.",
  },
  {
    key: 'per_try_timeout',
    label: 'Per-Try Timeout',
    type: 'string',
    placeholder: '300s',
    description: 'Bounds each attempt until its response starts; 0s disables it.',
  },
  {
    key: 'idle_timeout',
    label: 'Idle Timeout',
    type: 'string',
    placeholder: '60s',
    description: NATIVE_ONLY,
  },
  {
    key: 'first_byte_timeout',
    label: 'First-Byte Timeout',
    type: 'string',
    placeholder: '30s',
    description: NATIVE_ONLY,
  },
  { key: 'retry_count', label: 'Retry Count', type: 'number', min: 0, max: 5 },
  {
    key: 'retry_on',
    label: 'Retry On',
    type: 'string',
    placeholder: 'reset,connect-failure',
    description:
      "Retry conditions such as reset or connect-failure, added to the provider model's.",
  },
  {
    key: 'retriable_status_codes',
    label: 'Retriable Status Codes',
    type: 'number[]',
    description: "Added to the provider model's; retried under retriable-status-codes.",
  },
  {
    key: 'retry_back_off_base',
    label: 'Retry Back-off Base',
    type: 'string',
    placeholder: '25ms',
    description: NATIVE_ONLY,
  },
  {
    key: 'retry_back_off_max',
    label: 'Retry Back-off Max',
    type: 'string',
    placeholder: '250ms',
    description: NATIVE_ONLY,
  },
  {
    key: 'retry_after_max',
    label: 'Retry-After Max',
    type: 'string',
    placeholder: '30s',
    description: NATIVE_ONLY,
  },
]
export const DECISION_RELIABILITY_SCHEMA = mergeRouterFieldSchemas(
  routerConfigFieldsForRef('#/$defs/DecisionReliability'),
  DECISION_RELIABILITY_OVERRIDES,
)

const DECISION_FALLBACK_OVERRIDES: FieldSchema[] = [
  {
    key: 'enabled',
    label: 'Enabled',
    type: 'boolean',
    description:
      "Turns cross-model fallback on or off for this decision; unset keeps the recipe's.",
  },
  {
    key: 'max_attempts',
    label: 'Max Attempts',
    type: 'number',
    min: 0,
    description: 'Attempts across candidates, the first included.',
  },
  {
    key: 'total_timeout',
    label: 'Total Timeout',
    type: 'string',
    placeholder: '30s',
    description: 'Bounds the whole fallback chain.',
  },
  {
    key: 'per_attempt_timeout',
    label: 'Per-Attempt Timeout',
    type: 'string',
    placeholder: '10s',
    description: 'Bounds each candidate; it cannot exceed the total timeout.',
  },
  {
    key: 'retryable_status_codes',
    label: 'Retryable Status Codes',
    type: 'number[]',
    description: "Statuses that move on to the next candidate; replaces the recipe's list.",
  },
]
export const DECISION_FALLBACK_SCHEMA = mergeRouterFieldSchemas(
  routerConfigFieldsForRef('#/$defs/FallbackOverride'),
  DECISION_FALLBACK_OVERRIDES,
)

const DECISION_OUTPUT_CONTRACT_OVERRIDES: FieldSchema[] = [
  {
    key: 'type',
    label: 'Type',
    type: 'select',
    options: ['', 'choice', 'structured_json', 'reference_selection'],
  },
  {
    key: 'choice_set',
    label: 'Choice Set',
    type: 'object',
    fields: [{ key: 'values', label: 'Values', type: 'string[]' }],
  },
  {
    key: 'json_schema',
    label: 'JSON Schema',
    type: 'object',
    fields: [{ key: 'schema_ref', label: 'Schema Ref', type: 'string' }],
  },
  {
    key: 'reference',
    label: 'Reference Selection',
    type: 'object',
    fields: [
      { key: 'source', label: 'Source', type: 'string' },
      {
        key: 'id_format',
        label: 'ID Format',
        type: 'select',
        options: ['', 'index', 'reference_number'],
      },
    ],
  },
  {
    key: 'render',
    label: 'Rendering',
    type: 'object',
    fields: [
      { key: 'mode', label: 'Mode', type: 'select', options: ['', 'value', 'template'] },
      { key: 'template', label: 'Template', type: 'string' },
    ],
  },
  {
    key: 'extract',
    label: 'Extraction',
    type: 'object',
    fields: [
      { key: 'mode', label: 'Mode', type: 'select', options: ['', 'exact', 'json_object'] },
      { key: 'sources', label: 'Sources', type: 'string[]' },
    ],
  },
  {
    key: 'normalize',
    label: 'Normalization',
    type: 'object',
    fields: [{ key: 'defaults', label: 'Defaults', type: 'key-value' }],
  },
  {
    key: 'postprocess',
    label: 'Post-processing',
    type: 'object[]',
    fields: [{ key: 'type', label: 'Type', type: 'string', required: true }],
    itemLabel: 'Step',
    itemLabelKey: 'type',
  },
]
export const DECISION_OUTPUT_CONTRACT_SCHEMA = mergeRouterFieldSchemas(
  routerConfigFieldsForRef('#/$defs/OutputContractSpec'),
  DECISION_OUTPUT_CONTRACT_OVERRIDES,
)

const DECISION_DECLARATIVE_OVERRIDES: FieldSchema[] = [
  {
    key: 'candidateIterations',
    label: 'Candidate Iterations',
    type: 'object[]',
    itemLabel: 'Iteration',
    itemLabelKey: 'variable',
    fields: [
      { key: 'variable', label: 'Variable', type: 'string', required: true },
      { key: 'source', label: 'Source', type: 'string', required: true },
      {
        key: 'models',
        label: 'Models',
        type: 'object[]',
        fields: [
          { key: 'model', label: 'Model', type: 'string', required: true },
          { key: 'use_reasoning', label: 'Use Reasoning', type: 'boolean' },
          { key: 'weight', label: 'Weight', type: 'number' },
        ],
      },
      {
        key: 'outputs',
        label: 'Outputs',
        type: 'object[]',
        fields: [
          { key: 'type', label: 'Type', type: 'string', required: true },
          { key: 'value', label: 'Value', type: 'string' },
        ],
      },
    ],
  },
  {
    key: 'retention',
    label: 'Retention',
    type: 'object',
    fields: [
      { key: 'drop', label: 'Drop', type: 'boolean' },
      { key: 'ttl_turns', label: 'TTL Turns', type: 'number', min: 0 },
      { key: 'keep_current_model', label: 'Keep Current Model', type: 'boolean' },
      {
        key: 'prefer_prefix_retention',
        label: 'Prefer Prefix Retention',
        type: 'boolean',
      },
      { key: 'move', label: 'Move', type: 'select', options: ['', 'up', 'down', 'keep', 'next_model'] },
    ],
  },
  {
    key: 'output',
    label: 'Output',
    type: 'object',
    description:
      'The media the decision answers with; without it the decision answers in text. Every model the decision references must declare what the output needs.',
    fields: [
      {
        key: 'kind',
        label: 'Kind',
        type: 'string[]',
        placeholder: 'image',
        description:
          'text, image, audio or video; several kinds for one model that writes them all.',
      },
      { key: 'action', label: 'Action', type: 'select', options: ['generate', 'edit'] },
    ],
  },
  {
    key: 'tool_turn_hold',
    label: 'Tool Turn Hold',
    type: 'object',
    description:
      'Keep the selected model for a bounded number of tool turns and check the exit condition after each result.',
    fields: [
      {
        key: 'steps',
        label: 'Steps',
        type: 'number',
        min: 1,
        max: 32,
        required: true,
        description: 'Base number of additional tool turns within this instruction.',
      },
      {
        key: 'retry_steps',
        label: 'Retry steps',
        type: 'number',
        min: 0,
        max: 31,
        description: 'Optional reserve for the same unresolved failure. The total cannot exceed 32 turns.',
      },
      {
        key: 'exit',
        label: 'Exit condition',
        type: 'select',
        description:
          'failure_clear is the default. repair waits for recovery of the same operation. progress also releases a stalled loop on new feedback when no failure or timeout remains open in the window.',
      },
    ],
  },
  { key: 'annotations', label: 'Annotations', type: 'key-value' },
]
const declarativeKeys = new Set(['candidateIterations', 'retention', 'tool_turn_hold', 'output', 'annotations'])
export const DECISION_DECLARATIVE_SCHEMA = mergeRouterFieldSchemas(
  routerConfigFieldsForRef('#/$defs/Decision').filter((field) => declarativeKeys.has(field.key)),
  DECISION_DECLARATIVE_OVERRIDES,
)
