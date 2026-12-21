// A deterministic synthetic session and fleet that follow the routing-memory
// contract, for previewing the page on a Router that does not serve the API
// yet, and for tests. Labels and numbers only, like the real API. The
// decisions follow the session policy's semantics: a rule is reported only
// when it ruled out an action of higher utility, and the margin is the chosen
// action's utility over keep's.
import type {
  FleetView,
  ModelStep,
  Segment,
  SessionSummary,
  SessionView,
  Transition,
  TurnTrace,
  UtilityTerms,
} from './routingMemoryTypes'

/** mulberry32: a small seeded generator, so the sample never changes. */
function seeded(seed: number) {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = state
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const round = (value: number, digits = 4) => Number(value.toFixed(digits))

const STEPS = {
  local: { model: 'gemma-4-31b-it', effort: null },
  sonnet: { model: 'Claude-Sonnet-5-5', effort: 'low' },
  sonnetHigh: { model: 'Claude-Sonnet-5-5', effort: 'high' },
  opus: { model: 'Claude-Opus-5-5', effort: null },
  gemini: { model: 'gemini-4-hydrogen', effort: 'low' },
  kimi: { model: 'Kimi-K3.1-Pro', effort: null },
} satisfies Record<string, ModelStep>

type StepName = keyof typeof STEPS

/** The provider the sample's Router configuration serves each model from. */
export const SAMPLE_MODEL_PROVIDERS: Record<string, string> = {
  'gemma-4-31b-it': 'vllm',
  'Claude-Sonnet-5-5': 'anthropic',
  'Claude-Opus-5-5': 'anthropic',
  'gemini-4-hydrogen': 'gemini',
  'Kimi-K3.1-Pro': 'moonshot',
}

// Prices per million tokens: input, cache read, cache write, output.
const PRICES: Record<string, [number, number, number, number]> = {
  'gemma-4-31b-it': [0.2, 0.02, 0.25, 0.8],
  'Claude-Sonnet-5-5': [3, 0.3, 3.75, 15],
  'Claude-Opus-5-5': [15, 1.5, 18.75, 75],
  'gemini-4-hydrogen': [1.25, 0.125, 1.6, 10],
  'Kimi-K3.1-Pro': [0.6, 0.15, 0.6, 2.5],
}

interface PlannedTurn {
  segment: number
  continuity: string
  feedback: string
  role: string
  type: string
  step: StepName
  chosen: string
  gap: number
  failures?: number
  test?: 'pass' | 'fail'
  /** The rule that ruled out `top`, the action of highest utility. */
  rule?: string
  top?: string
  pace?: string
  fallback?: 'unavailable' | 'unanswered' | 'cue'
}

// Four task segments with a return to the first; escalations after negative
// feedback, one held by the switch budget; a step down on an ask for faster
// answers; an idle gap past the cache TTL; and fallbacks of each cause.
const PLAN: PlannedTurn[] = [
  {
    segment: 1,
    continuity: 'new',
    feedback: 'neutral',
    role: 'work',
    type: 'code',
    step: 'local',
    chosen: 'keep',
    gap: 0,
  },
  {
    segment: 1,
    continuity: 'continues',
    feedback: 'neutral',
    role: 'work',
    type: 'code',
    step: 'local',
    chosen: 'keep',
    gap: 22,
  },
  {
    segment: 1,
    continuity: 'continues',
    feedback: 'negative-implicit',
    role: 'work',
    type: 'code',
    step: 'local',
    chosen: 'keep',
    gap: 35,
    failures: 1,
    test: 'fail',
    fallback: 'cue',
  },
  {
    segment: 1,
    continuity: 'continues',
    feedback: 'negative-explicit',
    role: 'work',
    type: 'code',
    step: 'sonnet',
    chosen: 'model_up',
    gap: 18,
    failures: 2,
    test: 'fail',
  },
  {
    segment: 1,
    continuity: 'continues',
    feedback: 'neutral',
    role: 'work',
    type: 'code',
    step: 'sonnet',
    chosen: 'keep',
    gap: 41,
    test: 'pass',
  },
  {
    segment: 1,
    continuity: 'continues',
    feedback: 'positive',
    role: 'work',
    type: 'code',
    step: 'sonnet',
    chosen: 'keep',
    gap: 27,
    test: 'pass',
  },
  {
    segment: 2,
    continuity: 'new',
    feedback: 'neutral',
    role: 'question',
    type: 'explain',
    step: 'gemini',
    chosen: 'fresh',
    gap: 64,
  },
  {
    segment: 2,
    continuity: 'continues',
    feedback: 'neutral',
    role: 'question',
    type: 'explain',
    step: 'gemini',
    chosen: 'keep',
    gap: 30,
  },
  {
    segment: 2,
    continuity: 'continues',
    feedback: 'positive',
    role: 'question',
    type: 'explain',
    step: 'local',
    chosen: 'down',
    gap: 420,
    pace: 'faster',
    rule: 'explicit_faster',
    top: 'keep',
  },
  {
    segment: 3,
    continuity: 'new',
    feedback: 'neutral',
    role: 'work',
    type: 'design',
    step: 'local',
    chosen: 'keep',
    gap: 25,
  },
  {
    segment: 3,
    continuity: 'continues',
    feedback: 'negative-explicit',
    role: 'work',
    type: 'design',
    step: 'sonnetHigh',
    chosen: 'model_up',
    gap: 33,
  },
  {
    segment: 3,
    continuity: 'continues',
    feedback: 'negative-explicit',
    role: 'work',
    type: 'design',
    step: 'sonnetHigh',
    chosen: 'keep',
    gap: 29,
    rule: 'max_switches',
    top: 'model_up',
  },
  {
    segment: 3,
    continuity: 'continues',
    feedback: 'negative-explicit',
    role: 'work',
    type: 'design',
    step: 'opus',
    chosen: 'model_up',
    gap: 52,
  },
  {
    segment: 3,
    continuity: 'continues',
    feedback: 'neutral',
    role: 'work',
    type: 'design',
    step: 'opus',
    chosen: 'keep',
    gap: 38,
    rule: 'min_dwell',
    top: 'next_model',
  },
  {
    segment: 1,
    continuity: 'returns',
    feedback: 'neutral',
    role: 'work',
    type: 'code',
    step: 'opus',
    chosen: 'keep',
    gap: 47,
    rule: 'down_needs_a_reason',
    top: 'down',
  },
  {
    segment: 1,
    continuity: 'continues',
    feedback: 'positive',
    role: 'work',
    type: 'code',
    step: 'opus',
    chosen: 'keep',
    gap: 31,
    test: 'pass',
    rule: 'margin',
    top: 'next_model',
  },
  {
    segment: 4,
    continuity: 'new',
    feedback: 'neutral',
    role: 'chore',
    type: 'docs',
    step: 'kimi',
    chosen: 'down',
    gap: 90,
  },
  {
    segment: 4,
    continuity: 'continues',
    feedback: 'neutral',
    role: 'chore',
    type: 'docs',
    step: 'kimi',
    chosen: 'keep',
    gap: 26,
    fallback: 'unanswered',
  },
  {
    segment: 4,
    continuity: 'related',
    feedback: 'positive',
    role: 'chore',
    type: 'docs',
    step: 'kimi',
    chosen: 'keep',
    gap: 34,
  },
  {
    segment: 4,
    continuity: 'continues',
    feedback: 'neutral',
    role: 'chore',
    type: 'docs',
    step: 'kimi',
    chosen: 'keep',
    gap: 1250,
    fallback: 'unavailable',
  },
]

const BASE_ACTIONS = ['keep', 'effort_up', 'model_up', 'down'] as const
const MARGIN_USD = 0.02

function probabilities(top: string, keys: string[], confidence: number, random: () => number) {
  const rest = keys.filter((key) => key !== top)
  const weights = rest.map(() => 0.2 + random())
  const total = weights.reduce((sum, weight) => sum + weight, 0)
  const out: Record<string, number> = { [top]: round(confidence, 3) }
  rest.forEach((key, index) => {
    out[key] = round(((1 - confidence) * weights[index]) / total, 3)
  })
  return out
}

const utilityOf = (terms: Omit<UtilityTerms, 'u'>) =>
  round(
    terms.quality - terms.tokens - terms.cache - terms.latency - terms.friction - terms.hysteresis,
    4,
  )

/**
 * The actions' utilities: `top` leads, and a chosen action that a rule made
 * the choice instead sits just below it, under keep's margin for `margin`.
 */
function utilities(
  chosen: string,
  top: string,
  rule: string | undefined,
  random: () => number,
): Record<string, UtilityTerms> {
  const actions = [...new Set([...BASE_ACTIONS, chosen, top])]
  const out: Record<string, UtilityTerms> = {}
  for (const action of actions) {
    const terms = {
      quality: round(1.2 + random() * 1.4, 3),
      tokens: round(0.002 + random() * 0.05, 4),
      cache: action === 'keep' ? 0 : round(0.004 + random() * 0.03, 4),
      latency: round(random() * 0.004, 4),
      friction: action === 'keep' ? 0 : action === 'effort_up' ? 0.01 : 0.03,
      hysteresis: action === 'down' ? round(random() * 0.03, 4) : 0,
    }
    out[action] = { ...terms, u: utilityOf(terms) }
  }
  const setU = (action: string, u: number) => {
    const terms = out[action]
    terms.quality = round(terms.quality + (u - terms.u), 4)
    terms.u = utilityOf(terms)
  }
  const others = actions.filter((action) => action !== top && action !== chosen)
  const highest = Math.max(...others.map((action) => out[action].u))
  setU(top, highest + 0.08 + random() * 0.3)
  if (chosen !== top) {
    const below = rule === 'margin' ? 0.004 + random() * 0.012 : 0.01 + random() * 0.05
    setU(chosen, out[top].u - below)
  }
  return out
}

function costOf(step: ModelStep, prompt: number, cached: number, written: number, output: number) {
  const [input, read, write, out] = PRICES[step.model]
  const uncached = ((prompt - cached - written) * input) / 1e6
  const cacheRead = (cached * read) / 1e6
  const cacheWrite = (written * write) / 1e6
  const outputCost = (output * out) / 1e6
  return {
    uncached: round(uncached, 5),
    cache_read: round(cacheRead, 5),
    cache_write: round(cacheWrite, 5),
    output: round(outputCost, 5),
    total: round(uncached + cacheRead + cacheWrite + outputCost, 5),
  }
}

function warmCurve(ttl: number, share: number): [number, number][] {
  return [0, 60, 120, 240, ttl - 1, ttl, ttl + 120, ttl * 2].map((seconds) => [
    seconds,
    round(seconds < ttl ? share : 0, 3),
  ])
}

const key = (step: ModelStep) => `${step.model}|${step.effort ?? ''}`
const CONTINUITY = ['continues', 'related', 'returns', 'new']
const FEEDBACK = ['negative-explicit', 'negative-implicit', 'neutral', 'positive']

function buildSession(
  plan: PlannedTurn[],
  ref: string,
  harness: string,
  seed: number,
  start: number,
): SessionView {
  const random = seeded(seed)
  let clock = start
  let prefix = 9000
  let lastWriteAt = start
  let previous: ModelStep | null = null
  const turns: TurnTrace[] = plan.map((planned, index) => {
    clock += planned.gap * 1000
    const step = STEPS[planned.step]
    const switched = previous !== null && key(previous) !== key(step)
    const sinceWrite = (clock - lastWriteAt) / 1000
    const ttl = 300
    const pWarm = switched || sinceWrite >= ttl ? 0 : 0.85
    const promptTokens = Math.round(prefix + 1500 + random() * 2500)
    const cached = pWarm > 0 ? Math.round(prefix * 0.85) : 0
    const written =
      pWarm > 0 ? Math.round((promptTokens - prefix) * 0.6) : Math.round(promptTokens * 0.9)
    const output = Math.round(250 + random() * 900)
    const cost = costOf(step, promptTokens, cached, written, output)
    const keepStep = STEPS.local
    const bestStep = planned.feedback.startsWith('negative') ? STEPS.opus : step
    const feedbackConfidence = 0.55 + random() * 0.4
    const continuityConfidence = 0.6 + random() * 0.35
    const unanswered = planned.fallback === 'unavailable'
    const turn: TurnTrace = {
      turn: index + 1,
      at: new Date(clock).toISOString(),
      gap_s: planned.gap,
      segment_id: planned.segment,
      continuity: unanswered
        ? {}
        : probabilities(planned.continuity, CONTINUITY, continuityConfidence, random),
      feedback: unanswered
        ? {}
        : probabilities(planned.feedback, FEEDBACK, feedbackConfidence, random),
      confidence: unanswered ? 0 : round(Math.max(feedbackConfidence, continuityConfidence), 3),
      role: planned.role,
      type: planned.type,
      complexity: planned.step === 'opus' ? 'high' : planned.step === 'local' ? 'low' : 'medium',
      pace: planned.pace ?? (planned.gap > 300 ? 'slow' : 'normal'),
      source: planned.fallback ? 'fallback' : 'system_one',
      ...(planned.fallback ? { fallback_cause: planned.fallback } : {}),
      deterministic: {
        tool_results: Math.round(random() * 6),
        tool_failures: planned.failures ?? 0,
        test: planned.test ?? null,
        retry: planned.feedback === 'negative-explicit' && index % 2 === 1,
        interrupt: false,
      },
      cache: {
        prefix_tokens: prefix,
        last_write_at: new Date(lastWriteAt).toISOString(),
        ttl_s: ttl,
        p_warm_at_turn: round(pWarm, 3),
        curve: warmCurve(ttl, 0.85),
      },
      utilities: utilities(planned.chosen, planned.top ?? planned.chosen, planned.rule, random),
      chosen: planned.chosen,
      margin: 0,
      hysteresis_band: null,
      rule_fired: planned.rule ?? null,
      step,
      requests: 1 + Math.round(random() * 5),
      cost,
      counterfactual: {
        always_keep: {
          step: keepStep,
          cost: round(cost.total * (PRICES[keepStep.model][0] / PRICES[step.model][0]) * 1.05, 5),
        },
        always_best: {
          step: bestStep,
          cost: round(cost.total * (PRICES[bestStep.model][0] / PRICES[step.model][0]) * 1.35, 5),
        },
      },
      outcome: null,
      replay_ids: [],
    }
    // The API lists a turn's first 20 records.
    turn.replay_ids = Array.from(
      { length: Math.min(turn.requests, 20) },
      (_, request) =>
        `replay-${(seed % 1000).toString().padStart(3, '0')}-${(index + 1).toString().padStart(3, '0')}-${request + 1}`,
    )
    const keepU = turn.utilities.keep.u
    turn.margin = round(turn.utilities[turn.chosen].u - keepU, 4)
    turn.hysteresis_band = [keepU, round(keepU + MARGIN_USD, 4)]
    prefix = Math.round(prefix + 1800 + random() * 2200)
    // A harness compacts its context before it outgrows the window.
    if (prefix > 120_000) prefix = Math.round(9000 + random() * 6000)
    lastWriteAt = clock
    previous = step
    return turn
  })
  turns.forEach((turn, index) => {
    const next = turns[index + 1]
    const nextFeedback = next ? Object.entries(next.feedback).sort((a, b) => b[1] - a[1])[0] : null
    turn.outcome = {
      feedback: nextFeedback ? nextFeedback[0] : null,
      tool_failures: next?.deterministic.tool_failures ?? 0,
      test: next?.deterministic.test ?? null,
      retry: next?.deterministic.retry ?? false,
      interrupt: false,
      session_end: !next,
    }
  })

  const ids = [...new Set(turns.map((turn) => turn.segment_id))].sort((a, b) => a - b)
  const last = turns[turns.length - 1]
  const segments: Segment[] = ids.map((id) => {
    const own = turns.filter((turn) => turn.segment_id === id)
    const steps: ModelStep[] = []
    for (const turn of own)
      if (!steps.some((step) => key(step) === key(turn.step))) steps.push(turn.step)
    const returnsFrom = turns
      .filter(
        (turn, index) =>
          index > 0 &&
          turn.segment_id === id &&
          turns[index - 1].segment_id !== id &&
          turn.turn > own[0].turn,
      )
      .map((turn) => turns[turn.turn - 2].segment_id)
    return {
      id,
      type: own[0].type,
      role0: own[0].role,
      opened_turn: own[0].turn,
      last_turn: own[own.length - 1].turn,
      status: last.segment_id === id ? 'open' : 'left',
      turns: own.length,
      model_steps: steps,
      returns_from: [...new Set(returnsFrom)],
      opener_resolved_last: id % 2 === 1,
    }
  })

  const counts = new Map<string, Transition>()
  turns.forEach((turn, index) => {
    if (index === 0) return
    const from = turns[index - 1].step
    const id = `${key(from)}>${key(turn.step)}`
    const entry = counts.get(id) ?? { from, to: turn.step, count: 0 }
    entry.count += 1
    counts.set(id, entry)
  })

  const sum = (pick: (turn: TurnTrace) => number) =>
    round(
      turns.reduce((total, turn) => total + pick(turn), 0),
      4,
    )
  const actual = sum((turn) => turn.cost.total)
  const fallbacks = turns.filter((turn) => turn.source === 'fallback')
  const summary: SessionSummary = {
    session_ref: ref,
    harness,
    recipe: 'sample-recipe',
    first_at: turns[0].at,
    last_at: last.at,
    live: true,
    turns: turns.length,
    requests: turns.reduce((total, turn) => total + turn.requests, 0),
    segments: segments.length,
    cost_usd: {
      actual,
      always_keep: sum((turn) => turn.counterfactual.always_keep.cost),
      always_best: sum((turn) => turn.counterfactual.always_best.cost),
      current_mix: actual,
    },
    cache: {
      read_tokens: turns.reduce(
        (total, turn) => total + Math.round(turn.cache.prefix_tokens * turn.cache.p_warm_at_turn),
        0,
      ),
      write_tokens: turns.reduce(
        (total, turn) => total + (turn.cache.p_warm_at_turn > 0 ? 2000 : turn.cache.prefix_tokens),
        0,
      ),
      savings_usd: sum((turn) => turn.cost.cache_read * 9),
    },
    switches: turns.filter(
      (turn, index) => index > 0 && key(turn.step) !== key(turns[index - 1].step),
    ).length,
    escalations: turns.filter((turn) => turn.chosen === 'model_up' || turn.chosen === 'effort_up')
      .length,
    flaps: 0,
    fallbacks: fallbacks.length,
    recorded_turns: turns.length,
    unavailable_fallbacks: fallbacks.filter((turn) => turn.fallback_cause === 'unavailable').length,
  }
  return { summary, segments, turns, transitions: [...counts.values()] }
}

export const SAMPLE_SESSION_REF = 'sample-6f1c2a'
export const SAMPLE_LONG_SESSION_REF = 'sample-long-200'
const SAMPLE_START = Date.UTC(2026, 0, 15, 9, 0, 0)

export function sampleSession(): SessionView {
  return buildSession(PLAN, SAMPLE_SESSION_REF, 'claude_code', 8533, SAMPLE_START)
}

const LADDER: StepName[] = ['local', 'sonnet', 'sonnetHigh', 'opus']
const TASKS: [string, string][] = [
  ['work', 'code'],
  ['question', 'explain'],
  ['work', 'design'],
  ['chore', 'docs'],
  ['work', 'test'],
]

/** A long session of 200 turns, for the mini-map and for drawing a long session smoothly. */
function longPlan(count: number): PlannedTurn[] {
  const random = seeded(9020)
  const plan: PlannedTurn[] = []
  let segment = 1
  let opened = 1
  let rung = 0
  let sinceSwitch = 9
  let recentSwitches: number[] = []
  let lastModel: string = STEPS[LADDER[0]].model
  let left = 0
  for (let index = 0; index < count; index += 1) {
    const turn = index + 1
    let continuity = 'continues'
    let chosen = 'keep'
    let rule: string | undefined
    let top: string | undefined
    if (left <= 0) {
      if (index > 0) {
        continuity = 'new'
        segment = opened + 1
        opened = segment
      }
      left = 5 + Math.floor(random() * 14)
    }
    left -= 1
    const [role, type] = TASKS[(segment - 1) % TASKS.length]
    const roll = random()
    const feedback =
      roll < 0.12
        ? 'negative-explicit'
        : roll < 0.2
          ? 'negative-implicit'
          : roll < 0.45
            ? 'positive'
            : 'neutral'
    const budgetSpent = recentSwitches.filter((at) => turn - at <= 4).length >= 2
    if (continuity === 'new' && rung > 0 && random() < 0.6) {
      chosen = 'down'
      rung = Math.max(0, rung - 1 - Math.floor(random() * 2))
    } else if (feedback === 'negative-explicit' && rung < LADDER.length - 1) {
      // Sonnet's two rungs differ in effort only.
      const up = LADDER[rung] === 'sonnet' ? 'effort_up' : 'model_up'
      if (budgetSpent && up === 'model_up') {
        rule = 'max_switches'
        top = up
      } else {
        chosen = up
        rung += 1
      }
    } else if (sinceSwitch === 1 && feedback === 'neutral' && random() < 0.5) {
      rule = 'min_dwell'
      top = 'next_model'
    } else if (feedback === 'positive' && random() < 0.25) {
      rule = 'margin'
      top = 'next_model'
    }
    const model = STEPS[LADDER[rung]].model
    if (model === lastModel) sinceSwitch += 1
    else {
      sinceSwitch = 1
      if (index > 0) recentSwitches = [...recentSwitches, turn]
      lastModel = model
    }
    const fallbackRoll = random()
    const gapRoll = random()
    plan.push({
      segment,
      continuity,
      feedback,
      role,
      type,
      step: LADDER[rung],
      chosen,
      gap:
        index === 0
          ? 0
          : gapRoll < 0.06
            ? 400 + Math.round(random() * 1100)
            : 12 + Math.round(random() * 80),
      failures:
        feedback.startsWith('negative') && type === 'code'
          ? 1 + Math.floor(random() * 2)
          : undefined,
      test:
        type === 'test' || type === 'code'
          ? feedback.startsWith('negative')
            ? 'fail'
            : 'pass'
          : undefined,
      rule,
      top,
      fallback:
        fallbackRoll < 0.02
          ? 'unavailable'
          : fallbackRoll < 0.04
            ? 'unanswered'
            : fallbackRoll < 0.06
              ? 'cue'
              : undefined,
    })
  }
  return plan
}

export function sampleLongSession(): SessionView {
  const view = buildSession(
    longPlan(200),
    SAMPLE_LONG_SESSION_REF,
    'codex',
    9021,
    SAMPLE_START + 86400000,
  )
  return { ...view, summary: { ...view.summary, live: false } }
}

/** The sample session a session ref names: the long one, or else the first. */
export function sampleSessionView(ref: string | null): SessionView {
  return ref === SAMPLE_LONG_SESSION_REF ? sampleLongSession() : sampleSession()
}

export function sampleSessions(): SessionSummary[] {
  const base = sampleSession().summary
  const random = seeded(8534)
  const harnesses = ['claude_code', 'codex', 'opencode', 'openclaw', '']
  const more = Array.from({ length: 7 }, (_, index) => {
    const turns = 4 + Math.round(random() * 40)
    const actual = round(0.02 * turns * (0.6 + random()), 4)
    return {
      ...base,
      session_ref: `sample-${(index + 1).toString(16).padStart(6, '0')}`,
      harness: harnesses[index % harnesses.length],
      live: index < 2,
      turns,
      requests: turns * 3,
      recorded_turns: turns,
      segments: 1 + Math.round(random() * 4),
      cost_usd: {
        actual,
        always_keep: round(actual * 0.8, 4),
        always_best: round(actual * 1.4, 4),
        current_mix: actual,
      },
      switches: Math.round(random() * 5),
      escalations: Math.round(random() * 3),
      flaps: index === 5 ? 1 : 0,
      fallbacks: Math.round(random() * 2),
      unavailable_fallbacks: 0,
    }
  })
  return [base, sampleLongSession().summary, ...more]
}

export function sampleFleet(): FleetView {
  const random = seeded(8535)
  const bins = ['1-5', '6-10', '11-20', '21-40', '41-80', '81+']
  return {
    stickiness: bins.map((bin, index) => {
      const p50 = round(0.004 * (index + 1) ** 1.6 * (0.8 + random() * 0.4), 4)
      return {
        turns_bin: bin,
        sessions: Math.round(400 / (index + 1)),
        savings_usd_p50: p50,
        savings_usd_p90: round(p50 * (2 + random()), 4),
      }
    }),
    switching: ['claude_code', 'codex', 'opencode', 'openclaw', ''].map((group) => ({
      group,
      switch_rate_per_turn: round(0.04 + random() * 0.12, 4),
      flap_rate_per_turn: round(random() * 0.02, 4),
      escalations_per_turn: round(0.02 + random() * 0.08, 4),
    })),
    calibration: ['feedback', 'continuity'].flatMap((answer) =>
      Array.from({ length: 10 }, (_, index) => {
        const mid = index / 10 + 0.05
        const bias = answer === 'feedback' ? -0.06 : 0.05
        return {
          answer,
          bin_lo: round(index / 10, 2),
          bin_hi: round((index + 1) / 10, 2),
          n: Math.round(40 + random() * 300),
          observed_negative_rate: round(
            Math.min(
              1,
              Math.max(0, mid + bias * Math.sin(mid * Math.PI) + (random() - 0.5) * 0.06),
            ),
            3,
          ),
        }
      }),
    ),
    regret: [-0.05, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, 0.03, 0.04].map((bin) => ({
      bin_usd: bin,
      turns: Math.round(900 * Math.exp(-((bin - 0.005) ** 2) / 0.0004) + random() * 30),
    })),
    fallbacks_rate: 0.031,
    memory_errors_rate: 0.0004,
    recorded_turns: 12840,
    unrecorded_turns: 312,
    unavailable_rate: 0.009,
  }
}
