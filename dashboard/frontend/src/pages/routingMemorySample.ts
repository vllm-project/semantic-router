// A deterministic synthetic session and fleet that follow the routing-memory
// contract, for previewing the page on a Router that does not serve the API
// yet, and for tests. Labels and numbers only, like the real API.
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

const STEPS: Record<string, ModelStep> = {
  fast: { model: 'fast-model', effort: null },
  general: { model: 'general-model', effort: 'low' },
  generalHigh: { model: 'general-model', effort: 'high' },
  strong: { model: 'strong-model', effort: null },
}

// Prices per million tokens: input, cache read, cache write, output.
const PRICES: Record<string, [number, number, number, number]> = {
  'fast-model': [1, 0.1, 1.25, 5],
  'general-model': [3, 0.3, 3.75, 15],
  'strong-model': [15, 1.5, 18.75, 75],
}

interface PlannedTurn {
  segment: number
  continuity: string
  feedback: string
  role: string
  type: string
  step: keyof typeof STEPS
  chosen: string
  gap: number
  failures?: number
  test?: 'pass' | 'fail'
  rule?: string
}

// Four task segments with a return to the first, an escalation after negative
// feedback, an idle gap past the cache TTL, and a de-escalation.
const PLAN: PlannedTurn[] = [
  {
    segment: 1,
    continuity: 'new',
    feedback: 'neutral',
    role: 'work',
    type: 'code',
    step: 'fast',
    chosen: 'keep',
    gap: 0,
  },
  {
    segment: 1,
    continuity: 'continues',
    feedback: 'neutral',
    role: 'work',
    type: 'code',
    step: 'fast',
    chosen: 'keep',
    gap: 22,
  },
  {
    segment: 1,
    continuity: 'continues',
    feedback: 'negative-implicit',
    role: 'work',
    type: 'code',
    step: 'fast',
    chosen: 'keep',
    gap: 35,
    failures: 1,
    test: 'fail',
  },
  {
    segment: 1,
    continuity: 'continues',
    feedback: 'negative-explicit',
    role: 'work',
    type: 'code',
    step: 'general',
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
    step: 'general',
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
    step: 'general',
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
    step: 'general',
    chosen: 'keep',
    gap: 64,
  },
  {
    segment: 2,
    continuity: 'continues',
    feedback: 'neutral',
    role: 'question',
    type: 'explain',
    step: 'general',
    chosen: 'keep',
    gap: 30,
  },
  {
    segment: 2,
    continuity: 'continues',
    feedback: 'positive',
    role: 'question',
    type: 'explain',
    step: 'fast',
    chosen: 'down',
    gap: 420,
  },
  {
    segment: 3,
    continuity: 'new',
    feedback: 'neutral',
    role: 'work',
    type: 'design',
    step: 'fast',
    chosen: 'keep',
    gap: 25,
  },
  {
    segment: 3,
    continuity: 'continues',
    feedback: 'negative-explicit',
    role: 'work',
    type: 'design',
    step: 'generalHigh',
    chosen: 'model_up',
    gap: 33,
  },
  {
    segment: 3,
    continuity: 'continues',
    feedback: 'negative-explicit',
    role: 'work',
    type: 'design',
    step: 'strong',
    chosen: 'model_up',
    gap: 29,
  },
  {
    segment: 3,
    continuity: 'continues',
    feedback: 'neutral',
    role: 'work',
    type: 'design',
    step: 'strong',
    chosen: 'keep',
    gap: 52,
    rule: 'min_dwell',
  },
  {
    segment: 3,
    continuity: 'continues',
    feedback: 'positive',
    role: 'work',
    type: 'design',
    step: 'strong',
    chosen: 'keep',
    gap: 38,
  },
  {
    segment: 1,
    continuity: 'returns',
    feedback: 'neutral',
    role: 'work',
    type: 'code',
    step: 'strong',
    chosen: 'keep',
    gap: 47,
    rule: 'no_down_after_fix',
  },
  {
    segment: 1,
    continuity: 'continues',
    feedback: 'neutral',
    role: 'work',
    type: 'code',
    step: 'strong',
    chosen: 'keep',
    gap: 31,
    test: 'pass',
  },
  {
    segment: 4,
    continuity: 'new',
    feedback: 'neutral',
    role: 'chore',
    type: 'docs',
    step: 'general',
    chosen: 'down',
    gap: 90,
  },
  {
    segment: 4,
    continuity: 'continues',
    feedback: 'neutral',
    role: 'chore',
    type: 'docs',
    step: 'general',
    chosen: 'keep',
    gap: 26,
  },
  {
    segment: 4,
    continuity: 'related',
    feedback: 'positive',
    role: 'chore',
    type: 'docs',
    step: 'general',
    chosen: 'keep',
    gap: 34,
  },
  {
    segment: 4,
    continuity: 'continues',
    feedback: 'neutral',
    role: 'chore',
    type: 'docs',
    step: 'general',
    chosen: 'keep',
    gap: 1250,
  },
]

const ACTIONS = ['keep', 'effort_up', 'model_up', 'down'] as const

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

function utilities(chosen: string, random: () => number): Record<string, UtilityTerms> {
  const out: Record<string, UtilityTerms> = {}
  for (const action of ACTIONS) {
    const quality = round(1.2 + random() * 1.4, 3)
    const tokens = round(0.002 + random() * 0.05, 4)
    const cache = action === 'keep' ? 0 : round(0.004 + random() * 0.03, 4)
    const latency = round(random() * 0.004, 4)
    const friction = action === 'keep' ? 0 : action === 'effort_up' ? 0.01 : 0.03
    const hysteresis = action === 'down' ? round(random() * 0.03, 4) : 0
    out[action] = { quality, tokens, cache, latency, friction, hysteresis, u: 0 }
  }
  // The chosen action leads by a small margin, as the policy's margin requires.
  for (const action of ACTIONS) {
    const terms = out[action]
    if (action === chosen)
      terms.quality = round(
        Math.max(...ACTIONS.map((a) => out[a].quality)) + 0.08 + random() * 0.3,
        3,
      )
    terms.u = round(
      terms.quality -
        terms.tokens -
        terms.cache -
        terms.latency -
        terms.friction -
        terms.hysteresis,
      4,
    )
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

export function sampleSession(): SessionView {
  const random = seeded(8533)
  const start = Date.UTC(2026, 0, 15, 9, 0, 0)
  let clock = start
  let prefix = 9000
  let lastWriteAt = start
  let previous: ModelStep | null = null
  const turns: TurnTrace[] = PLAN.map((plan, index) => {
    clock += plan.gap * 1000
    const step = STEPS[plan.step]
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
    const keepStep = STEPS.fast
    const bestStep = plan.feedback.startsWith('negative') ? STEPS.strong : step
    const feedbackConfidence = 0.55 + random() * 0.4
    const continuityConfidence = 0.6 + random() * 0.35
    const turn: TurnTrace = {
      turn: index + 1,
      at: new Date(clock).toISOString(),
      gap_s: plan.gap,
      segment_id: plan.segment,
      continuity: probabilities(
        plan.continuity,
        ['continues', 'related', 'returns', 'new'],
        continuityConfidence,
        random,
      ),
      feedback: probabilities(
        plan.feedback,
        ['negative-explicit', 'negative-implicit', 'neutral', 'positive'],
        feedbackConfidence,
        random,
      ),
      confidence: round(Math.max(feedbackConfidence, continuityConfidence), 3),
      role: plan.role,
      type: plan.type,
      complexity: plan.step === 'strong' ? 'high' : plan.step === 'fast' ? 'low' : 'medium',
      pace: plan.gap > 300 ? 'slow' : 'normal',
      source: index === 8 ? 'fallback' : 'system_one',
      deterministic: {
        tool_results: Math.round(random() * 6),
        tool_failures: plan.failures ?? 0,
        test: plan.test ?? null,
        retry: plan.feedback === 'negative-explicit' && index % 2 === 1,
        interrupt: false,
      },
      cache: {
        prefix_tokens: prefix,
        last_write_at: new Date(lastWriteAt).toISOString(),
        ttl_s: ttl,
        p_warm_at_turn: round(pWarm, 3),
        curve: warmCurve(ttl, 0.85),
      },
      utilities: utilities(plan.chosen, random),
      chosen: plan.chosen,
      margin: 0,
      hysteresis_band: null,
      rule_fired: plan.rule ?? null,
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
      replay_ids: [`replay-${(index + 1).toString().padStart(3, '0')}`],
    }
    const ranked = Object.entries(turn.utilities).sort((a, b) => b[1].u - a[1].u)
    turn.margin = round(ranked[0][1].u - ranked[1][1].u, 4)
    const chosenU = turn.utilities[turn.chosen].u
    turn.hysteresis_band = [round(chosenU - 0.02, 4), round(chosenU + 0.02, 4)]
    prefix = Math.round(prefix + 1800 + random() * 2200)
    lastWriteAt = clock
    previous = step
    return turn
  })
  turns.forEach((turn, index) => {
    const next = turns[index + 1]
    turn.outcome = {
      feedback: next ? Object.entries(next.feedback).sort((a, b) => b[1] - a[1])[0][0] : null,
      tool_failures: next?.deterministic.tool_failures ?? 0,
      test: next?.deterministic.test ?? null,
      retry: next?.deterministic.retry ?? false,
      interrupt: false,
      session_end: !next,
    }
  })

  const segments: Segment[] = [1, 2, 3, 4].map((id) => {
    const own = turns.filter((turn) => turn.segment_id === id)
    const steps: ModelStep[] = []
    for (const turn of own)
      if (!steps.some((step) => key(step) === key(turn.step))) steps.push(turn.step)
    return {
      id,
      type: own[0].type,
      role0: own[0].role,
      opened_turn: own[0].turn,
      last_turn: own[own.length - 1].turn,
      status: id === 4 ? 'open' : 'closed',
      turns: own.length,
      model_steps: steps,
      returns_from: id === 1 ? [3] : [],
      opener_resolved_last: id !== 2,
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
  const summary: SessionSummary = {
    session_ref: 'sample-6f1c2a',
    harness: 'claude_code',
    recipe: 'sample-recipe',
    first_at: turns[0].at,
    last_at: turns[turns.length - 1].at,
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
    fallbacks: turns.filter((turn) => turn.source === 'fallback').length,
  }
  return { summary, segments, turns, transitions: [...counts.values()] }
}

export function sampleSessions(): SessionSummary[] {
  const base = sampleSession().summary
  const random = seeded(8534)
  const harnesses = ['claude_code', 'codex', 'opencode', 'api']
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
    }
  })
  return [base, ...more]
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
    switching: ['claude_code', 'codex', 'opencode', 'api'].map((group) => ({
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
  }
}
