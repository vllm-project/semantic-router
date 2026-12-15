// A Claude Code session as Router Replay keeps it, for the session replay's
// tests and screenshots: the run API's lean calls and the list API's lean
// records (showDetails=false), with every field name and label the Router
// writes. The values are made up; no text of any request is in it.

import type { RunCall, RunResponse } from './insightsRunTypes'

export const REPLAY_SESSION = 'key_7c41d2:3f0b9c1e-2a7d-4c55-9e11-58a4d0c2b7e6'
const START = Date.parse('2026-12-13T10:40:00Z')
const HAIKU = 'Claude-Haiku-5-5'
const SONNET = 'Claude-Sonnet-5-5'
const KIMI = 'Kimi-K3.1-Pro'

const at = (seconds: number) => new Date(START + seconds * 1000).toISOString()
const id = (n: number) =>
  `${n.toString(16).padStart(2, '0')}c9e4b7a1d0f3e8c2b6a5d4f1e0c9b8a7`.slice(0, 32)

type Raw = Record<string, unknown>

// Claude Code names its session but not its conversations, so the Router
// keys each conversation on how it starts: the main thread, the Explore
// sub-agent's, and the one the harness opens to title the session.
const conversationIdentity = (conversation: string, memoryKey: string) => ({
  scope: 'conversation',
  headers: { session: 'x-claude-code-session-id', conversation: 'x-conversation-id' },
  session: {
    source: 'header:x-claude-code-session-id',
    required: true,
    status: 'present',
    hash: '9c2e41ab',
  },
  conversation: { source: 'message_hash', required: true, status: 'present', hash: conversation },
  memory_key_hash: memoryKey,
})
const identity = conversationIdentity('a3f09c1d', '5be0c3d1')
const subagentIdentity = conversationIdentity('b81e44f2', '71c2f0ae')
const titleIdentity = conversationIdentity('e07d55a9', '2d9a6b13')

const answers = (rule: string, options: Record<string, number>) =>
  Object.fromEntries(Object.entries(options).map(([key, p]) => [`systemone:${rule}:${key}`, p]))

const usage = (prompt: number, cached: number, written: number, output: number, cost: number) => ({
  prompt_tokens: prompt,
  cached_prompt_tokens: cached,
  cache_write_tokens: written,
  completion_tokens: output,
  total_tokens: prompt + output,
  actual_cost: cost,
  currency: 'USD',
  provider_cache: {
    state: 'complete',
    uncached_input: { tokens: prompt - cached - written, provenance: 'authoritative' },
    cache_read: { tokens: cached, provenance: 'authoritative' },
    cache_write: { tokens: written, provenance: 'authoritative' },
    output: { tokens: output, provenance: 'authoritative' },
    cache_write_5m: { tokens: written, provenance: 'authoritative' },
    cache_write_1h: { tokens: 0, provenance: 'authoritative' },
    cache_savings: cached * 0.0000009,
  },
  cost_accounting: {
    pricing_source: 'configured',
    router_calls: [
      { kind: 'decision_model', model: 'd3.1-nano', calls: 1, cost: 0.00002, currency: 'USD' },
    ],
  },
})

const terms = (
  u: number,
  quality: number,
  tokens: number,
  cache: number,
  latency: number,
  friction = 0,
  hysteresis = 0,
) => ({
  p: 0.5 + quality / 2,
  quality,
  tokens,
  cache,
  latency,
  friction,
  hysteresis,
  u,
})

function record(n: number, seconds: number, fields: Raw): Raw {
  return {
    id: id(n),
    timestamp: at(seconds),
    request_id: `req-${id(n).slice(0, 12)}`,
    session_id: REPLAY_SESSION,
    turn_index: 0,
    recipe: 'agentic-mix',
    decision_tier: 1,
    decision_priority: 500,
    original_model: 'vllm-sr/auto',
    lifecycle_state: 'completed',
    response_status: 200,
    streaming: true,
    signals: {},
    agent: { harness: 'claude_code', request_class: 'main' },
    ...fields,
  }
}

const held = (
  n: number,
  seconds: number,
  model: string,
  turn: number,
  prompt: number,
  output: number,
  ms: number,
): Raw =>
  record(n, seconds, {
    turn_index: turn,
    decision: turn === 0 ? 'start' : 'deeper',
    selected_model: model,
    reasoning_effort: model === HAIKU ? 'low' : 'medium',
    selection_method: 'hold_decision',
    duration_ms: ms,
    route_diagnostics: {
      previous_model: model,
      selected_model: model,
      session_action: 'hard_lock',
      session_phase: 'tool_loop',
      session_reason: 'active_tool_loop',
      hard_lock_reason: 'active_tool_loop',
    },
    session_policy: {
      identity,
      mode: 'apply',
      action: 'hard_lock',
      phase: 'tool_loop',
      current_model: model,
      selected_model: model,
      active_tool_loop: true,
      hard_locked: true,
    },
    ...usage(prompt, prompt - 900, 900, output, (prompt * 0.1 + output * 5) / 1e6),
  })

/** The session's records as the list API returns them, oldest first. */
export const REPLAY_RECORDS: Raw[] = [
  record(1, 0, {
    decision: 'start',
    selected_model: HAIKU,
    reasoning_effort: 'low',
    reasoning_effort_source: 'decision',
    selection_method: 'static',
    confidence_score: 0.91,
    confidence_score_available: true,
    duration_ms: 6420,
    signal_values: {
      ...answers('continuity', { continues: 0.01, related: 0.01, 'returns:1': 0.01, new: 0.97 }),
      ...answers('feedback', {
        'negative-explicit': 0.01,
        'negative-implicit': 0.02,
        neutral: 0.94,
        positive: 0.03,
      }),
      ...answers('complexity', { easy: 0.62, medium: 0.3, hard: 0.08 }),
      ...answers('role', { ask: 0.71, do: 0.29 }),
      ...answers('pace', { faster: 0.12, normal: 0.8, deeper: 0.08 }),
      ...answers('task_type', { code: 0.91, knowledge: 0.05, writing: 0.02, other: 0.02 }),
    },
    signals: { domain: ['computer_science'], agent: ['main'] },
    route_diagnostics: {
      selected_model: HAIKU,
      session_action: 'establish_baseline',
      session_phase: 'user_turn',
      decision_ranking: {
        strategy: 'priority',
        decided_by: 'priority',
        winner: 'start',
        candidates: 2,
        runner_up: 'keep',
      },
    },
    session_policy: {
      identity,
      mode: 'observe',
      action: 'establish_baseline',
      phase: 'user_turn',
      utility: {
        version: 1,
        mode: 'observe',
        calibration_id: 'w5h-20261212-517b1a5b+tt-20261213-f4915baf',
        instr: 1,
        segment: 1,
        complexity: 'easy',
        pace: 'normal',
        held: { model: '', rung: 0 },
        evidence: {
          negatives: 0,
          negative: 0.03,
          tool_results: 0,
          tool_failures: 0,
          gap_odds: 0,
          continuing: 0.02,
          p_warm: 0,
          prefix_tokens: 21800,
        },
        actions: {},
        steps: {},
        chosen: '',
        margin: 0,
        continuity: { continues: 0.01, related: 0.01, 'returns:1': 0.01, new: 0.97 },
        feedback: {
          'negative-explicit': 0.01,
          'negative-implicit': 0.02,
          neutral: 0.94,
          positive: 0.03,
        },
        task_type: { code: 0.91, knowledge: 0.05, writing: 0.02, other: 0.02 },
        fresh_gate: {
          mode: 'observe',
          calibration_id: 'w5h-20261212-517b1a5b+tt-20261213-f4915baf',
          code: true,
          type_source: 'question',
          p_code: 0.91,
          score: 1.25,
          threshold: 0.801496,
          pass: true,
          model: HAIKU,
        },
      },
    },
    ...usage(23412, 0, 21800, 612, 0.0391),
  }),
  held(2, 7, HAIKU, 0, 24105, 188, 2210),
  held(3, 13, HAIKU, 0, 25020, 342, 3105),
  record(4, 20, {
    decision: 'explore',
    selected_model: HAIKU,
    reasoning_effort: 'low',
    selection_method: 'static',
    duration_ms: 4120,
    agent: {
      harness: 'claude_code',
      id: 'ad63effbc9a5',
      parent_id: '',
      type: 'Explore',
      request_class: 'subagent',
    },
    signals: { agent: ['subagent'] },
    route_diagnostics: { selected_model: HAIKU, session_action: 'none' },
    session_policy: {
      identity: subagentIdentity,
      mode: 'observe',
      action: 'establish_baseline',
      phase: 'user_turn',
    },
    ...usage(9411, 0, 8800, 455, 0.0129),
  }),
  record(5, 31, {
    decision: 'explore',
    selected_model: HAIKU,
    reasoning_effort: 'low',
    selection_method: 'hold_decision',
    duration_ms: 2980,
    agent: {
      harness: 'claude_code',
      id: 'ad63effbc9a5',
      parent_id: '',
      type: 'Explore',
      request_class: 'subagent',
    },
    route_diagnostics: {
      selected_model: HAIKU,
      previous_model: HAIKU,
      session_action: 'hard_lock',
      hard_lock_reason: 'active_tool_loop',
    },
    session_policy: {
      identity: subagentIdentity,
      mode: 'observe',
      action: 'hard_lock',
      phase: 'tool_loop',
      current_model: HAIKU,
      selected_model: HAIKU,
      active_tool_loop: true,
      hard_locked: true,
    },
    ...usage(10220, 9411, 300, 610, 0.0021),
  }),
  record(6, 220, {
    turn_index: 1,
    decision: 'deeper',
    // The served model: Kimi answered after Sonnet's 500; route_diagnostics keeps the routed one.
    selected_model: KIMI,
    reasoning_effort: 'medium',
    reasoning_effort_source: 'ladder',
    ladder_move: 'model_up',
    selection_method: 'retention_move',
    confidence_score: 0.86,
    confidence_score_available: true,
    duration_ms: 9480,
    signals: { keyword: ['cue-reask'], domain: ['computer_science'], agent: ['main'] },
    signal_values: {
      ...answers('continuity', { continues: 0.93, related: 0.04, 'returns:1': 0.01, new: 0.02 }),
      ...answers('feedback', {
        'negative-explicit': 0.09,
        'negative-implicit': 0.79,
        neutral: 0.1,
        positive: 0.02,
      }),
      ...answers('complexity', { easy: 0.21, medium: 0.48, hard: 0.31 }),
      ...answers('role', { ask: 0.34, do: 0.66 }),
      ...answers('pace', { faster: 0.05, normal: 0.41, deeper: 0.54 }),
      ...answers('task_type', { code: 0.88, knowledge: 0.08, writing: 0.02, other: 0.02 }),
    },
    route_diagnostics: {
      previous_model: HAIKU,
      proposal_model: SONNET,
      selected_model: SONNET,
      session_action: 'switch',
      session_phase: 'user_turn',
      session_reason: 'retention_move',
      decision_ranking: {
        strategy: 'priority',
        decided_by: 'priority',
        winner: 'deeper',
        candidates: 3,
        runner_up: 'keep',
      },
    },
    session_policy: {
      identity,
      mode: 'apply',
      action: 'switch',
      phase: 'user_turn',
      current_model: HAIKU,
      selected_model: SONNET,
      memory_turn_count: 5,
      switch_count: 0,
      idle_known: true,
      idle_for_seconds: 187,
      candidate_models: [HAIKU, SONNET, KIMI],
      utility: {
        version: 1,
        mode: 'apply',
        calibration_id: 'w5h-20261212-517b1a5b+tt-20261213-f4915baf',
        value_usd: 1,
        instr: 2,
        segment: 1,
        complexity: 'medium',
        pace: 'deeper',
        held: { model: HAIKU, effort: 'low', rung: 1 },
        evidence: {
          negatives: 0,
          negative: 0.88,
          tool_results: 4,
          tool_failures: 1,
          test: 'fail',
          retry: true,
          gap_odds: 1.82,
          continuing: 0.97,
          p_warm: 0.41,
          prefix_tokens: 21800,
        },
        actions: {
          keep: terms(-0.0412, 0.2731, -0.0094, 0.0061, -0.0011),
          effort_up: terms(0.1032, 0.4302, -0.0161, 0.0061, -0.0042, -0.02),
          model_up: terms(0.219, 0.6125, -0.0388, -0.0101, -0.0046, -0.02),
          next_model: terms(0.1501, 0.5918, -0.0302, -0.0101, -0.0044, -0.05, -0.02),
        },
        steps: {
          keep: { model: HAIKU, effort: 'low', rung: 1 },
          effort_up: { model: HAIKU, effort: 'high', rung: 1 },
          model_up: { model: SONNET, effort: 'medium', rung: 2 },
          next_model: { model: KIMI, effort: 'medium', rung: 2 },
        },
        chosen: 'model_up',
        runner_up: 'next_model',
        margin: 0.0689,
        continuity: { continues: 0.93, related: 0.04, 'returns:1': 0.01, new: 0.02 },
        feedback: {
          'negative-explicit': 0.09,
          'negative-implicit': 0.79,
          neutral: 0.1,
          positive: 0.02,
        },
        task_type: { code: 0.88, knowledge: 0.08, writing: 0.02, other: 0.02 },
        applied: true,
      },
      failover: {
        avoided: [{ v: 'anthropic', until: Math.round((START + 820_000) / 1000), s: 500 }],
        reordered: true,
      },
    },
    outcomes: [
      {
        source: 'fallback',
        target: 'request',
        target_ref: KIMI,
        verdict: 'completed',
        reason: 'succeeded',
        metadata: {
          initial_model: SONNET,
          fallback_model: KIMI,
          attempts: '2',
          final_status: 'succeeded',
          execution_record: JSON.stringify({
            request_id: `req-${id(6).slice(0, 12)}`,
            initial_model: SONNET,
            selected_model: KIMI,
            attempts: [
              {
                attempt_id: 'a1',
                ordinal: 1,
                model: SONNET,
                backend: 'gateway-anthropic',
                status_code: 500,
                trigger_class: 'server_error',
                retryable: true,
                duration_ns: 412_000_000,
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
                discarded: false,
              },
              {
                attempt_id: 'a2',
                ordinal: 2,
                model: KIMI,
                backend: 'gateway-moonshot',
                status_code: 200,
                retryable: false,
                duration_ns: 8_904_000_000,
                prompt_tokens: 26410,
                completion_tokens: 1288,
                total_tokens: 27698,
                discarded: false,
              },
            ],
            start_time: at(220),
            total_duration_ns: 9_331_000_000,
            final_status: 'succeeded',
            usage_summary: {
              billable_prompt_tokens: 26410,
              billable_completion_tokens: 1288,
              billable_total_tokens: 27698,
              discarded_prompt_tokens: 0,
              discarded_completion_tokens: 0,
              discarded_total_tokens: 0,
            },
            visited_models: [SONNET, KIMI],
          }),
        },
      },
    ],
    ...usage(26410, 0, 26410, 1288, 0.0461),
  }),
  held(7, 232, KIMI, 1, 27900, 402, 3880),
  record(8, 270, {
    turn_index: 1,
    request_kind: 'compaction',
    decision: 'housekeeping',
    selected_model: HAIKU,
    reasoning_effort: 'low',
    selection_method: 'static',
    duration_ms: 5120,
    agent: { harness: 'claude_code', request_class: 'compaction' },
    signals: { agent: ['compaction'] },
    route_diagnostics: { selected_model: HAIKU, session_action: 'none' },
    session_policy: { identity, mode: 'observe', action: 'none', phase: 'user_turn' },
    ...usage(30120, 0, 0, 1840, 0.0161),
  }),
  record(9, 730, {
    turn_index: 2,
    decision: 'start',
    selected_model: HAIKU,
    reasoning_effort: 'low',
    selection_method: 'static',
    duration_ms: 7140,
    signals: { agent: ['main'] },
    route_diagnostics: {
      previous_model: KIMI,
      selected_model: HAIKU,
      session_action: 'switch',
      session_phase: 'user_turn',
      signal_errors: {
        'systemone:continuity': 'systemone_timeout',
        'systemone:feedback': 'systemone_timeout',
        'systemone:complexity': 'systemone_timeout',
        'systemone:role': 'systemone_timeout',
        'systemone:pace': 'systemone_timeout',
        'systemone:task_type': 'systemone_timeout',
      },
    },
    session_policy: {
      identity,
      mode: 'observe',
      action: 'switch',
      phase: 'user_turn',
      current_model: KIMI,
      selected_model: HAIKU,
      memory_turn_count: 8,
      switch_count: 1,
      idle_known: true,
      idle_for_seconds: 455,
      utility: {
        version: 1,
        mode: 'observe',
        instr: 3,
        segment: 2,
        complexity: 'medium',
        held: { model: KIMI, effort: 'medium', rung: 2 },
        evidence: {
          negatives: 0,
          negative: 0,
          tool_results: 0,
          tool_failures: 0,
          gap_odds: 0.4,
          continuing: 0,
          p_warm: 0.02,
          prefix_tokens: 21800,
        },
        actions: {
          keep: terms(0.0231, 0.3302, -0.0281, -0.0004, -0.0031),
          fresh: terms(0.0589, 0.3102, -0.0112, -0.0068, -0.0021, -0.05),
          down: terms(0.0442, 0.2988, -0.0098, -0.0068, -0.002, -0.02),
        },
        steps: {
          keep: { model: KIMI, effort: 'medium', rung: 2 },
          fresh: { model: HAIKU, effort: 'low', rung: 1 },
          down: { model: HAIKU, effort: 'low', rung: 1 },
        },
        chosen: 'fresh',
        runner_up: 'down',
        margin: 0.0147,
        rule: 'margin',
        fallback: true,
        fallback_cause: 'unavailable',
      },
    },
    ...usage(22880, 0, 21800, 930, 0.0378),
  }),
  held(10, 739, HAIKU, 2, 23610, 220, 2050),
  record(11, 812, {
    turn_index: 3,
    decision: 'keep',
    selected_model: HAIKU,
    reasoning_effort: 'low',
    selection_method: 'session_policy',
    duration_ms: 5260,
    signals: { keyword: ['cue-back'], agent: ['main'] },
    signal_values: {
      ...answers('continuity', { continues: 0.06, related: 0.07, 'returns:1': 0.81, new: 0.06 }),
      ...answers('feedback', {
        'negative-explicit': 0.01,
        'negative-implicit': 0.03,
        neutral: 0.31,
        positive: 0.65,
      }),
      ...answers('complexity', { easy: 0.58, medium: 0.35, hard: 0.07 }),
      ...answers('role', { ask: 0.62, do: 0.38 }),
      ...answers('pace', { faster: 0.2, normal: 0.74, deeper: 0.06 }),
      ...answers('task_type', { code: 0.83, knowledge: 0.12, writing: 0.03, other: 0.02 }),
    },
    route_diagnostics: {
      previous_model: HAIKU,
      selected_model: HAIKU,
      session_action: 'stay',
      session_phase: 'user_turn',
      session_reason: 'stay_has_best_adjusted_score',
      // From a Router that records stage times: ms from the record's timestamp, taken after routing.
      stage_timings: {
        memory_load: { start_ms: -415.9, duration_ms: 0.002, outcome: 'hit' },
        signals: { start_ms: -415.8, duration_ms: 412.6 },
        decision: { start_ms: -3.1, duration_ms: 0.021 },
        selection: { start_ms: -3.05, duration_ms: 2.61 },
        session_policy: { start_ms: -2.9, duration_ms: 0.004 },
        upstream: {
          start_ms: 0.42,
          duration_ms: 5259.1,
          first_byte_ms: 1105.6,
          first_token_ms: 1190.3,
        },
        memory_update: { start_ms: 5259.8, duration_ms: 0.031, outcome: 'stored' },
      },
      skipped_questions: { difficulty: 'not_needed', needs_reasoning: 'not_needed' },
    },
    session_policy: {
      identity,
      mode: 'apply',
      action: 'stay',
      phase: 'user_turn',
      current_model: HAIKU,
      selected_model: HAIKU,
      memory_turn_count: 10,
      switch_count: 2,
      idle_known: true,
      idle_for_seconds: 66,
      utility: {
        version: 1,
        mode: 'apply',
        instr: 4,
        segment: 1,
        opener_resolved: true,
        complexity: 'easy',
        pace: 'normal',
        held: { model: HAIKU, effort: 'low', rung: 1 },
        evidence: {
          negatives: 1,
          negative: 0.04,
          tool_results: 2,
          tool_failures: 0,
          test: 'pass',
          gap_odds: 0.31,
          continuing: 0.81,
          p_warm: 0.86,
          prefix_tokens: 23610,
        },
        actions: {
          keep: terms(0.0812, 0.3507, -0.0071, 0.0198, -0.0012),
          model_up: terms(0.041, 0.5231, -0.0391, -0.0212, -0.0048, -0.02, -0.02),
          return: terms(0.0601, 0.4102, -0.0301, -0.0157, -0.0031, -0.02),
        },
        steps: {
          keep: { model: HAIKU, effort: 'low', rung: 1 },
          model_up: { model: SONNET, effort: 'medium', rung: 2 },
          return: { model: KIMI, effort: 'medium', rung: 2 },
        },
        chosen: 'keep',
        runner_up: 'return',
        margin: 0.0211,
        continuity: { continues: 0.06, related: 0.07, 'returns:1': 0.81, new: 0.06 },
        feedback: {
          'negative-explicit': 0.01,
          'negative-implicit': 0.03,
          neutral: 0.31,
          positive: 0.65,
        },
        task_type: { code: 0.83, knowledge: 0.12, writing: 0.03, other: 0.02 },
        applied: true,
      },
    },
    ...usage(24822, 23610, 1212, 540, 0.0061),
  }),
  record(12, 816, {
    turn_index: 4,
    request_kind: 'session_title',
    decision: 'housekeeping',
    selected_model: HAIKU,
    reasoning_effort: 'low',
    selection_method: 'static',
    duration_ms: 940,
    agent: { harness: 'claude_code', request_class: 'auxiliary' },
    signals: { agent: ['auxiliary'] },
    route_diagnostics: { selected_model: HAIKU, session_action: 'none' },
    session_policy: {
      identity: titleIdentity,
      mode: 'observe',
      action: 'none',
      phase: 'user_turn',
    },
    ...usage(412, 0, 0, 18, 0.0005),
  }),
]

const RECORD_CALL: Record<number, Partial<RunCall>> = {
  1: { request_class: 'main' },
  2: { markers: ['tool_loop'] },
  3: { markers: ['tool_loop'] },
  4: {
    agent: 'subagent 1',
    agent_type: 'Explore',
    request_class: 'subagent',
    markers: ['subagent_start'],
  },
  5: {
    agent: 'subagent 1',
    agent_type: 'Explore',
    request_class: 'subagent',
    markers: ['tool_loop'],
  },
  6: { markers: ['switch', 'fallback'] },
  7: { markers: ['tool_loop'] },
  8: { request_class: 'compaction', markers: ['compaction'] },
  9: { markers: ['switch'] },
  10: { markers: ['tool_loop'] },
  11: { markers: ['switch'], final_answer: true },
  12: { request_kind: 'session_title', request_class: 'auxiliary', markers: ['housekeeping'] },
}

/** The session's calls as the run API returns them. */
export const REPLAY_CALLS: RunCall[] = REPLAY_RECORDS.map((raw, index) => {
  const n = index + 1
  const fields = raw as {
    id: string
    timestamp: string
    duration_ms: number
    decision?: string
    selected_model?: string
    reasoning_effort?: string
    selection_method?: string
    prompt_tokens?: number
    completion_tokens?: number
    actual_cost?: number
    route_diagnostics?: { session_action?: string; previous_model?: string }
  }
  return {
    record_id: fields.id,
    agent: 'main',
    timestamp: fields.timestamp,
    duration_ms: fields.duration_ms,
    recipe: 'agentic-mix',
    decision: fields.decision,
    model: fields.selected_model,
    previous_model: fields.route_diagnostics?.previous_model,
    effort: fields.reasoning_effort,
    selection_method: fields.selection_method,
    session_action: fields.route_diagnostics?.session_action,
    lifecycle_state: 'completed',
    response_status: 200,
    prompt_tokens: fields.prompt_tokens,
    completion_tokens: fields.completion_tokens,
    cost: fields.actual_cost,
    currency: 'USD',
    ...RECORD_CALL[n],
  }
})

const cost = REPLAY_CALLS.reduce((sum, call) => sum + (call.cost ?? 0), 0)

/** The session's run, as the run API answers it. */
export const REPLAY_RUN: RunResponse = {
  object: 'router_replay.run',
  run: {
    session_id: REPLAY_SESSION,
    harness: 'claude_code',
    started_at: at(0),
    ended_at: at(818),
    duration_ms: 818_260,
    calls: REPLAY_CALLS.length,
    agents: [
      {
        label: 'main',
        calls: 10,
        first_call_at: at(0),
        last_call_at: at(812),
        models: [HAIKU, SONNET, KIMI],
        cost: {
          unpriced_records: 0,
          unpriced_router_calls: 0,
          prompt_tokens: 0,
          completion_tokens: 0,
        },
      },
      {
        label: 'subagent 1',
        id: 'ad63effbc9a5',
        parent: 'main',
        type: 'Explore',
        calls: 2,
        first_call_at: at(20),
        last_call_at: at(31),
        models: [HAIKU],
        cost: {
          unpriced_records: 0,
          unpriced_router_calls: 0,
          prompt_tokens: 0,
          completion_tokens: 0,
        },
      },
    ],
    models: [
      { name: HAIKU, value: 10 },
      { name: KIMI, value: 2 },
    ],
    outcome: { status: 'answered', tool_results: 6, tool_failures: 1 },
    cost: {
      by_currency: [{ currency: 'USD', total: cost, router_call_spend: 0.00022 }],
      unpriced_records: 0,
      unpriced_router_calls: 0,
      prompt_tokens: REPLAY_CALLS.reduce((sum, call) => sum + (call.prompt_tokens ?? 0), 0),
      completion_tokens: REPLAY_CALLS.reduce((sum, call) => sum + (call.completion_tokens ?? 0), 0),
    },
    events: {
      tool_loop: 6,
      subagent_start: 1,
      compaction: 1,
      housekeeping: 1,
      fallback: 1,
      switch: 3,
    },
  },
  calls: REPLAY_CALLS,
}
