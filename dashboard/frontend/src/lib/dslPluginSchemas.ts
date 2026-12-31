import { SIGNAL_TYPES } from '../generated/routerConfigContract'
import { resolveCapabilityPluginFieldSchema } from './dslCapabilityPluginSchemas'
import type { FieldSchema } from './dslSchemaTypes'

// Per-plugin field schemas for the decision-editor DSL. Extracted out of
// dslSchemas.ts (which imports getCuratedPluginFieldSchema and merges it
// with router-schema-derived fields as the exported getPluginFieldSchema)
// because this combined switch grew past the repo's function-length
// structure cap — see dslSchemas.ts's own file-level note. Each plugin
// case below is its own small helper instead of one large switch, matching
// this directory's narrow-module convention.
export function getCuratedPluginFieldSchema(pluginType: string): FieldSchema[] {
  const capabilityFields = resolveCapabilityPluginFieldSchema(pluginType)
  if (capabilityFields) return capabilityFields
  switch (pluginType) {
    case 'system_prompt':
      return getSystemPromptPluginFieldSchema()
    case 'response_guard':
      return getResponseGuardPluginFieldSchema()
    case 'router_replay':
      return []
    case 'header_mutation':
      return getHeaderMutationPluginFieldSchema()
    case 'fast_response':
      return getFastResponsePluginFieldSchema()
    case 'tools':
      return getToolsPluginFieldSchema()
    case 'request_params':
      return getRequestParamsFieldSchema()
    default:
      return [{ key: 'enabled', label: 'Enabled', type: 'boolean' }]
  }
}

function getSystemPromptPluginFieldSchema(): FieldSchema[] {
  return [
    { key: 'enabled', label: 'Enabled', type: 'boolean' },
    {
      key: 'system_prompt',
      label: 'System Prompt',
      type: 'string',
      required: true,
      placeholder: 'You are a helpful assistant...',
    },
    {
      key: 'mode',
      label: 'Mode',
      type: 'select',
      options: ['', 'replace', 'insert'],
      description:
        "Insert before the caller's system prompt (default), or replace every system and developer instruction the caller sent",
    },
  ]
}

function getResponseGuardPluginFieldSchema(): FieldSchema[] {
  return [
    {
      key: 'rules',
      label: 'Rules',
      type: 'object[]',
      required: true,
      description: 'Read in order over each answer; the first rule that blocks ends the read.',
      addLabel: 'Add rule',
      emptyLabel: 'No rules.',
      itemLabel: 'Rule',
      itemLabelKey: 'action',
      fields: [
        {
          key: 'when',
          label: 'When',
          type: 'rule',
          required: true,
          options: [...SIGNAL_TYPES],
          description:
            'Signals by name: jailbreak, safety and systemone rules with stage: response, and every hallucination and refusal rule, read the answer; any other reads the request.',
        },
        {
          key: 'action',
          label: 'Action',
          type: 'select',
          required: true,
          options: ['block', 'annotate', 'none'],
          description:
            'Refuse the answer with HTTP 400, deliver it with x-vsr-warnings, or only record it',
        },
        {
          key: 'details',
          label: 'Details',
          type: 'boolean',
          description: 'With annotate, also write a note at the head of the answer',
        },
      ],
    },
    {
      key: 'on_unknown',
      label: 'On Unknown',
      type: 'select',
      options: ['', 'block', 'annotate', 'none'],
      description:
        'What a rule does when a response-stage signal it reads could not be read (default annotate)',
    },
    {
      key: 'hold_stream',
      label: 'Hold stream',
      type: 'boolean',
      description:
        'Hold a streamed answer until the guard reads it so annotate-only codes reach x-vsr-warnings (costs time to first token)',
    },
  ]
}

function getHeaderMutationPluginFieldSchema(): FieldSchema[] {
  return [
    {
      key: 'add',
      label: 'Add Headers',
      type: 'object[]',
      description: 'Headers inserted when they are not already present.',
      addLabel: 'Add header',
      emptyLabel: 'No headers to add.',
      itemLabel: 'Header',
      itemLabelKey: 'name',
      fields: [
        { key: 'name', label: 'Header Name', type: 'string', required: true },
        { key: 'value', label: 'Header Value', type: 'string', required: true },
      ],
    },
    {
      key: 'update',
      label: 'Update Headers',
      type: 'object[]',
      description: 'Headers overwritten before forwarding the request.',
      addLabel: 'Add header update',
      emptyLabel: 'No headers to update.',
      itemLabel: 'Header',
      itemLabelKey: 'name',
      fields: [
        { key: 'name', label: 'Header Name', type: 'string', required: true },
        { key: 'value', label: 'Header Value', type: 'string', required: true },
      ],
    },
    {
      key: 'delete',
      label: 'Delete Headers',
      type: 'string[]',
      placeholder: 'Header name to delete',
    },
  ]
}

function getFastResponsePluginFieldSchema(): FieldSchema[] {
  return [
    {
      key: 'message',
      label: 'Message',
      type: 'string',
      required: true,
      placeholder: 'I cannot help with that request.',
      description: 'The response message returned directly to the client',
    },
    {
      key: 'block',
      label: 'Block the request',
      type: 'boolean',
      description: 'Refuse the request with HTTP 400 and this message instead of answering with it',
    },
  ]
}

function getToolsPluginFieldSchema(): FieldSchema[] {
  return [
    { key: 'enabled', label: 'Enabled', type: 'boolean' },
    {
      key: 'policy',
      label: 'Policy',
      type: 'object',
      description: 'Allow, block or remove tools by name; runs before the selection',
      fields: [
        {
          key: 'mode',
          label: 'Mode',
          type: 'select',
          options: ['passthrough', 'filtered', 'none'],
        },
        {
          key: 'allow_tools',
          label: 'Allow Tools',
          type: 'string[]',
          placeholder: 'Tool name to allow',
        },
        {
          key: 'block_tools',
          label: 'Block Tools',
          type: 'string[]',
          placeholder: 'Tool name to block',
        },
        {
          key: 'strip_tool_history',
          label: 'Strip Tool History',
          type: 'boolean',
          description:
            'With mode none, remove prior tool calls and results from the provider-bound body',
        },
      ],
    },
    {
      key: 'select',
      label: 'Select',
      type: 'object',
      description:
        'The decision model chooses the tools the request needs, among its own (filter) or a catalog (add)',
      fields: [
        {
          key: 'mode',
          label: 'Mode',
          type: 'select',
          options: ['filter', 'add'],
          required: true,
        },
        {
          key: 'tools_db_path',
          label: 'Tool Catalog',
          type: 'string',
          placeholder: 'config/tools_db.json',
          description: 'Add mode: the catalog the decision model adds tools from',
        },
        {
          key: 'match',
          label: 'Match',
          type: 'object',
          fields: [
            {
              key: 'recall',
              label: 'Recall',
              type: 'object',
              description: 'Narrows a long tool list by BM25 before the judge',
              fields: [
                { key: 'method', label: 'Method', type: 'select', options: ['bm25'] },
                { key: 'top_k', label: 'Top K', type: 'number' },
                { key: 'min_similarity', label: 'Min Similarity', type: 'number' },
              ],
            },
            {
              key: 'judge',
              label: 'Judge',
              type: 'object',
              fields: [
                { key: 'preset', label: 'Preset', type: 'string', placeholder: 'tool_rank' },
                { key: 'deployment', label: 'Deployment', type: 'string' },
                { key: 'top_k', label: 'Top K', type: 'number', placeholder: '3' },
                { key: 'min_ratio', label: 'Min Ratio', type: 'number', placeholder: '0.1' },
                { key: 'min_score', label: 'Min Score', type: 'number' },
                {
                  key: 'max_candidates',
                  label: 'Max Candidates',
                  type: 'number',
                  placeholder: '255',
                  description: 'At most 255 tools are offered; more are truncated, never refused',
                },
              ],
            },
          ],
        },
        {
          key: 'need_threshold',
          label: 'Need Threshold',
          type: 'number',
          placeholder: '0.5',
          description: 'Below this P(tool_need), no tools are kept or added',
        },
        {
          key: 'preserve_count',
          label: 'Preserve Count',
          type: 'number',
          description: "Filter mode: the request's first tools are always kept",
        },
        {
          key: 'on_error',
          label: 'On Error',
          type: 'select',
          options: ['keep', 'strip', 'skip', 'fail'],
          description: 'Filter: keep, strip or fail; add: skip or fail',
        },
        {
          key: 'input',
          label: 'Input',
          type: 'object',
          fields: [{ key: 'history', label: 'Read Earlier User Turns', type: 'boolean' }],
        },
        { key: 'timeout_ms', label: 'Timeout (ms)', type: 'number', placeholder: '1000' },
      ],
    },
  ]
}

export function getRequestParamsFieldSchema(): FieldSchema[] {
  return [
    {
      key: 'blocked_params',
      label: 'Blocked Params',
      type: 'string[]',
      placeholder: 'Parameter name to block',
      description: 'Request body parameters to strip before forwarding',
    },
    {
      key: 'default_max_tokens',
      label: 'Default Max Tokens',
      type: 'string',
      placeholder: '4096 or auto',
      description:
        "Default max_tokens when unset by the caller, or 'auto' to use available model output capacity",
    },
    {
      key: 'max_tokens_limit',
      label: 'Max Tokens Limit',
      type: 'number',
      min: 1,
      placeholder: '4096',
      description: 'Maximum allowed value for max_tokens',
    },
    {
      key: 'max_n',
      label: 'Max N',
      type: 'number',
      min: 1,
      placeholder: '1',
      description: 'Maximum allowed value for n (number of completions)',
    },
    {
      key: 'temperature',
      label: 'Default Temperature',
      type: 'number',
      min: 0,
      max: 2,
      placeholder: '1.0',
      description: 'Default sampling temperature in [0, 2] when unset by the caller',
    },
    {
      key: 'top_p',
      label: 'Default Top P',
      type: 'number',
      min: 0,
      max: 1,
      placeholder: '0.95',
      description: 'Default nucleus sampling threshold in [0, 1] when unset by the caller',
    },
    {
      key: 'top_k',
      label: 'Default Top K',
      type: 'number',
      min: -1,
      placeholder: '64',
      description: 'Default top-k sampling cutoff (>= -1) when unset by the caller',
    },
    {
      key: 'min_p',
      label: 'Default Min P',
      type: 'number',
      min: 0,
      max: 1,
      placeholder: '0.0',
      description: 'Default min-p sampling threshold in [0, 1] when unset by the caller',
    },
    {
      key: 'repetition_penalty',
      label: 'Default Repetition Penalty',
      type: 'number',
      placeholder: '1.0',
      description: 'Default repetition penalty (> 0) when unset by the caller',
    },
    {
      key: 'frequency_penalty',
      label: 'Default Frequency Penalty',
      type: 'number',
      min: -2,
      max: 2,
      placeholder: '0.0',
      description: 'Default frequency penalty in [-2, 2] when unset by the caller',
    },
    {
      key: 'presence_penalty',
      label: 'Default Presence Penalty',
      type: 'number',
      min: -2,
      max: 2,
      placeholder: '0.0',
      description: 'Default presence penalty in [-2, 2] when unset by the caller',
    },
  ]
}
