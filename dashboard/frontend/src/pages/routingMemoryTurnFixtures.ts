// Sessions as the Router's routing-memory API builds them
// (extproc buildRoutingMemoryView) when the session policy left turns
// unscored, beside scored ones, for tests. Every field takes the value the
// Router gives it: an unrecorded turn has empty answers, no cache reading and
// an empty curve; a turn's tool results come from the next turn's trace; the
// always-best counterfactual is the turn's own step and cost; `role` and
// `hysteresis_band` are never set. Labels and numbers only.
import type {
  ModelStep,
  Probabilities,
  Segment,
  SessionSummary,
  SessionView,
  Transition,
  TurnTrace,
  UtilityTerms,
} from './routingMemoryTypes'

const SONNET_HIGH: ModelStep = { model: 'Claude-Sonnet-5-5', effort: 'high' }
const HAIKU: ModelStep = { model: 'Claude-Haiku-5-5' }
const OPUS: ModelStep = { model: 'Claude-Opus-5-5' }
const GEMINI_LOW: ModelStep = { model: 'gemini-4-hydrogen', effort: 'low' }

// Prices per million tokens: input, cache read, cache write, output.
const PRICES: Record<string, [number, number, number, number]> = {
  'Claude-Sonnet-5-5': [3, 0.3, 3.75, 15],
  'Claude-Haiku-5-5': [1, 0.1, 1.25, 5],
  'Claude-Opus-5-5': [15, 1.5, 18.75, 75],
  'gemini-4-hydrogen': [1.25, 0.125, 1.6, 10],
}

/** A record id in the shape Replay gives one: 32 hex characters. */
export function fixtureRecordId(seed: number, index: number): string {
  let state = (seed * 2654435761 + index * 40503) >>> 0
  let out = ''
  while (out.length < 32) {
    state = (Math.imul(state ^ (state >>> 15), 2246822519) + 0x9e3779b9) >>> 0
    out += state.toString(16).padStart(8, '0')
  }
  return out.slice(0, 32)
}

interface Tokens {
  prompt: number
  cached: number
  written: number
  output: number
}

function priced(model: string, tokens: Tokens) {
  const [input, read, write, out] = PRICES[model]
  const uncached = (Math.max(tokens.prompt - tokens.cached - tokens.written, 0) * input) / 1e6
  const cacheRead = (tokens.cached * read) / 1e6
  const cacheWrite = (tokens.written * write) / 1e6
  const output = (tokens.output * out) / 1e6
  return {
    uncached,
    cache_read: cacheRead,
    cache_write: cacheWrite,
    output,
    total: uncached + cacheRead + cacheWrite + output,
  }
}

/** What one user turn's records and its first record's trace hold. */
interface PlannedTurn {
  at: string
  type: string
  step: ModelStep
  requests: number
  tokens: Tokens
  /** The session policy's trace on the turn's first record; none is unrecorded. */
  trace?: {
    segment: number
    continuity: Probabilities
    feedback: Probabilities
    complexity: string
    pace: string
    fallbackCause?: string
    prefix: number
    pWarm: number
    utilities: Record<string, UtilityTerms>
    chosen: string
    margin: number
    rule?: string
    /** What it read of the last instruction's loop, which the API gives the turn before. */
    evidence: { toolResults: number; toolFailures: number; test: string; retry: boolean }
  }
  /** Seconds since the previous turn's last record. */
  gap: number
}

const terms = (
  quality: number,
  tokens: number,
  cache: number,
  latency: number,
  friction: number,
  hysteresis = 0,
): UtilityTerms => ({
  quality,
  tokens,
  cache,
  latency,
  friction,
  hysteresis,
  u: Number((quality - tokens - cache - latency - friction - hysteresis).toFixed(6)),
})

const key = (step: ModelStep) => `${step.model}|${step.effort ?? ''}`

function build(
  ref: string,
  harness: string,
  recipe: string,
  seed: number,
  plan: PlannedTurn[],
): SessionView {
  const keepStep = plan[0].step
  const turns: TurnTrace[] = plan.map((planned, index) => {
    const trace = planned.trace
    const cost = priced(planned.step.model, planned.tokens)
    const next = plan[index + 1]?.trace
    const confidence = trace
      ? Math.max(0, ...Object.values(trace.continuity), ...Object.values(trace.feedback))
      : 0
    return {
      turn: index + 1,
      at: planned.at,
      gap_s: planned.gap,
      segment_id: trace?.segment ?? 1,
      continuity: trace?.continuity ?? {},
      feedback: trace?.feedback ?? {},
      confidence,
      role: '',
      type: planned.type,
      complexity: trace?.complexity ?? '',
      pace: trace?.pace ?? '',
      source: trace ? (trace.fallbackCause ? 'fallback' : 'system_one') : 'unrecorded',
      ...(trace?.fallbackCause ? { fallback_cause: trace.fallbackCause } : {}),
      deterministic: next
        ? {
            tool_results: next.evidence.toolResults,
            tool_failures: next.evidence.toolFailures,
            test: next.evidence.test,
            retry: next.evidence.retry,
            interrupt: false,
          }
        : { tool_results: 0, tool_failures: 0, test: 'none', retry: false, interrupt: false },
      cache: {
        prefix_tokens: trace?.prefix ?? 0,
        last_write_at: index > 0 ? plan[index - 1].at : null,
        ttl_s: 300,
        p_warm_at_turn: trace?.pWarm ?? 0,
        curve: trace
          ? [
              [0, trace.pWarm],
              [299, trace.pWarm],
              [300, 0],
            ]
          : [],
      },
      utilities: trace?.utilities ?? {},
      chosen: trace?.chosen ?? '',
      margin: trace?.margin ?? 0,
      hysteresis_band: null,
      rule_fired: trace?.rule ?? null,
      step: planned.step,
      requests: planned.requests,
      cost,
      counterfactual: {
        always_keep: { step: keepStep, cost: priced(keepStep.model, planned.tokens).total },
        always_best: { step: planned.step, cost: cost.total },
      },
      outcome: null,
      replay_ids: Array.from({ length: Math.min(planned.requests, 20) }, (_, request) =>
        fixtureRecordId(seed + index, request),
      ),
    }
  })
  turns.forEach((turn, index) => {
    const next = turns[index + 1]
    const top = next
      ? Object.entries(next.feedback).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))[0]
      : undefined
    turn.outcome = {
      feedback: top ? top[0] : null,
      tool_failures: turn.deterministic.tool_failures,
      test: turn.deterministic.test,
      retry: turn.deterministic.retry,
      interrupt: turn.deterministic.interrupt,
      session_end: !next,
    }
  })

  const transitions: Transition[] = []
  let switches = 0
  let flaps = 0
  turns.forEach((turn, index) => {
    if (index === 0) return
    const from = turns[index - 1].step
    if (key(from) !== key(turn.step)) {
      switches += 1
      if (
        index > 1 &&
        turns.slice(Math.max(0, index - 4), index - 1).some((t) => key(t.step) === key(turn.step))
      )
        flaps += 1
    }
    const link = transitions.find((t) => key(t.from) === key(from) && key(t.to) === key(turn.step))
    if (link) link.count += 1
    else transitions.push({ from, to: turn.step, count: 1 })
  })

  const segments: Segment[] = []
  turns.forEach((turn, index) => {
    let segment = segments.find((s) => s.id === turn.segment_id)
    if (!segment) {
      segment = {
        id: turn.segment_id,
        type: turn.type,
        role0: '',
        opened_turn: turn.turn,
        last_turn: turn.turn,
        status: 'open',
        turns: 0,
        model_steps: [],
        returns_from: [],
        opener_resolved_last: false,
      }
      segments.push(segment)
    } else if (index > 0 && turns[index - 1].segment_id !== turn.segment_id) {
      if (!segment.returns_from.includes(turns[index - 1].segment_id))
        segment.returns_from.push(turns[index - 1].segment_id)
    }
    segment.last_turn = turn.turn
    segment.turns += 1
    if (!segment.model_steps.some((step) => key(step) === key(turn.step)))
      segment.model_steps.push(turn.step)
  })
  const last = turns[turns.length - 1]
  segments.sort((a, b) => a.id - b.id)
  for (const segment of segments) if (segment.id !== last.segment_id) segment.status = 'left'

  const actual = turns.reduce((sum, turn) => sum + turn.cost.total, 0)
  const recorded = turns.filter((turn) => turn.source !== 'unrecorded')
  const fallbacks = turns.filter((turn) => turn.source === 'fallback')
  const summary: SessionSummary = {
    session_ref: ref,
    harness,
    recipe,
    first_at: turns[0].at,
    last_at: last.at,
    live: false,
    turns: turns.length,
    requests: turns.reduce((sum, turn) => sum + turn.requests, 0),
    segments: segments.length,
    cost_usd: {
      actual,
      always_keep: turns.reduce((sum, turn) => sum + turn.counterfactual.always_keep.cost, 0),
      always_best: actual,
      current_mix: actual,
    },
    cache: {
      read_tokens: plan.reduce((sum, turn) => sum + turn.tokens.cached, 0),
      write_tokens: plan.reduce((sum, turn) => sum + turn.tokens.written, 0),
      savings_usd: plan.reduce((sum, turn) => {
        const [input, read] = PRICES[turn.step.model]
        return sum + (turn.tokens.cached * (input - read)) / 1e6
      }, 0),
    },
    switches,
    escalations: turns.filter((turn) => turn.chosen === 'model_up' || turn.chosen === 'effort_up')
      .length,
    flaps,
    fallbacks: fallbacks.length,
    recorded_turns: recorded.length,
    unavailable_fallbacks: fallbacks.filter((turn) => turn.fallback_cause === 'unavailable').length,
  }
  return { summary, segments, turns, transitions }
}

export const API_CLIENT_SESSION_REF = '3b9e51c07a2d84f6'
export const AGENT_SESSION_REF = '7d1f0c2ab94e6a13'

/**
 * A plain API client's session recorded with no session-policy trace: one
 * user turn of 3,993 requests, of which the API lists the first 20 records.
 */
export function apiClientSession(): SessionView {
  return build(API_CLIENT_SESSION_REF, '', 'default', 4100, [
    {
      at: '2026-12-13T09:12:40Z',
      type: 'implement',
      step: SONNET_HIGH,
      requests: 3993,
      tokens: { prompt: 47840, cached: 0, written: 0, output: 10645 },
      gap: 0,
    },
  ])
}

/**
 * A Claude Code session with every state the turn detail draws: the first
 * turn (a trace with no step held yet), a scored keep the margin held, a side
 * request and a resumed tool loop that lead their own turns with no trace, an
 * escalation, a turn whose decision call failed, a decision that lists no
 * models, and a scored last turn.
 */
export function agentSession(): SessionView {
  const claudePrefix = 21800
  return build(AGENT_SESSION_REF, 'claude_code', 'default', 7300, [
    {
      at: '2026-12-13T21:02:11Z',
      type: 'start',
      step: SONNET_HIGH,
      requests: 6,
      tokens: { prompt: 64200, cached: 43600, written: 18400, output: 3900 },
      gap: 0,
      trace: {
        segment: 1,
        continuity: {},
        feedback: {},
        complexity: 'medium',
        pace: '',
        prefix: 0,
        pWarm: 0,
        utilities: {},
        chosen: '',
        margin: 0,
        evidence: { toolResults: 0, toolFailures: 0, test: '', retry: false },
      },
    },
    {
      at: '2026-12-13T21:04:37Z',
      type: 'implement',
      step: SONNET_HIGH,
      requests: 11,
      tokens: { prompt: 241500, cached: 215300, written: 21900, output: 8200 },
      gap: 41.3,
      trace: {
        segment: 1,
        continuity: { continues: 0.86, related: 0.09, new: 0.05 },
        feedback: {
          'negative-implicit': 0.58,
          neutral: 0.31,
          positive: 0.08,
          'negative-explicit': 0.03,
        },
        complexity: 'medium',
        pace: '',
        prefix: claudePrefix + 21400,
        pWarm: 0.92,
        utilities: {
          keep: terms(0.7712, 0.0398, 0, 0.0002, 0),
          model_up: terms(0.8461, 0.0986, 0, 0.0004, 0, 0),
          down: terms(0.6105, 0.0131, 0.0208, 0.0011, 0),
        },
        chosen: 'keep',
        margin: 0,
        rule: 'margin',
        evidence: { toolResults: 5, toolFailures: 1, test: 'fail', retry: false },
      },
    },
    {
      at: '2026-12-13T21:04:41Z',
      type: 'start',
      step: HAIKU,
      requests: 1,
      tokens: { prompt: 2100, cached: 0, written: 0, output: 18 },
      gap: 3.2,
    },
    {
      at: '2026-12-13T21:04:43Z',
      type: 'implement',
      step: SONNET_HIGH,
      requests: 14,
      tokens: { prompt: 498300, cached: 470100, written: 24600, output: 11800 },
      gap: 1.8,
    },
    {
      at: '2026-12-13T21:09:02Z',
      type: 'implement',
      step: OPUS,
      requests: 8,
      tokens: { prompt: 371200, cached: 0, written: 352600, output: 9600 },
      gap: 96,
      trace: {
        segment: 1,
        continuity: { continues: 0.91, related: 0.06, new: 0.03 },
        feedback: {
          'negative-explicit': 0.74,
          'negative-implicit': 0.17,
          neutral: 0.07,
          positive: 0.02,
        },
        complexity: 'hard',
        pace: '',
        prefix: 46300,
        pWarm: 0.88,
        utilities: {
          keep: terms(0.4931, 0.0412, 0, 0.0003, 0),
          model_up: terms(0.8874, 0.1955, 0.0434, 0.0005, 0.02),
          down: terms(0.3006, 0.0139, 0.0229, 0.0012, 0.05),
        },
        chosen: 'model_up',
        margin: 0.1569,
        evidence: { toolResults: 9, toolFailures: 2, test: 'fail', retry: false },
      },
    },
    {
      at: '2026-12-13T21:11:30Z',
      type: 'implement',
      step: OPUS,
      requests: 5,
      tokens: { prompt: 302900, cached: 281200, written: 15800, output: 5100 },
      gap: 52,
      trace: {
        segment: 1,
        continuity: {},
        feedback: {},
        complexity: 'medium',
        pace: '',
        fallbackCause: 'unavailable',
        prefix: 61800,
        pWarm: 0.9,
        utilities: {
          keep: terms(0.8155, 0.1288, 0, 0.0003, 0),
          down: terms(0.7302, 0.0405, 0.0234, 0.0021, 0.02),
          next_model: terms(0.7988, 0.0936, 0.0518, 0.0021, 0.05),
        },
        chosen: 'keep',
        margin: 0,
        evidence: { toolResults: 3, toolFailures: 0, test: 'pass', retry: false },
      },
    },
    {
      at: '2026-12-13T21:21:47Z',
      type: 'ask',
      step: GEMINI_LOW,
      requests: 2,
      tokens: { prompt: 18800, cached: 0, written: 0, output: 1400 },
      gap: 610,
      trace: {
        segment: 2,
        continuity: { new: 0.81, continues: 0.12, related: 0.07 },
        feedback: { positive: 0.66, neutral: 0.3, 'negative-implicit': 0.04 },
        complexity: 'easy',
        pace: '',
        prefix: 0,
        pWarm: 0,
        utilities: {},
        chosen: '',
        margin: 0,
        evidence: { toolResults: 6, toolFailures: 0, test: 'pass', retry: false },
      },
    },
    {
      at: '2026-12-13T21:23:05Z',
      type: 'implement',
      step: OPUS,
      requests: 7,
      tokens: { prompt: 344100, cached: 0, written: 329700, output: 6300 },
      gap: 75,
      trace: {
        segment: 1,
        continuity: { 'returns:1': 0.72, continues: 0.2, new: 0.08 },
        feedback: { neutral: 0.7, positive: 0.24, 'negative-implicit': 0.06 },
        complexity: 'medium',
        pace: '',
        prefix: 67900,
        pWarm: 0,
        utilities: {
          keep: terms(0.8207, 0.1398, 0, 0.0034, 0),
          return: terms(0.8207, 0.1398, 0, 0.0034, 0),
          down: terms(0.7113, 0.0311, 0.0412, 0.0034, 0.05),
        },
        chosen: 'keep',
        margin: 0,
        evidence: { toolResults: 2, toolFailures: 0, test: 'pass', retry: false },
      },
    },
  ])
}

/**
 * The same session as a Router that names why each unscored turn went
 * unscored would send it (`unscored_reason`).
 */
export function agentSessionWithReasons(): SessionView {
  const view = agentSession()
  const reasons: Record<number, string> = {
    1: 'first_instruction',
    3: 'side_request',
    4: 'tool_turn',
    7: 'no_decision',
  }
  return {
    ...view,
    turns: view.turns.map((turn) =>
      reasons[turn.turn] ? { ...turn, unscored_reason: reasons[turn.turn] } : turn,
    ),
  }
}
