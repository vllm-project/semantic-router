import { describe, expect, it, vi } from 'vitest'

import {
  RoutingMemoryError,
  fetchRoutingMemory,
  fleetUrl,
  sessionUrl,
  sessionsUrl,
} from './routingMemoryApi'
import { exportFileName } from './routingMemoryExport'
import {
  MODEL_PALETTE,
  PALETTE,
  deltaLabel,
  dominantStep,
  formatDuration,
  formatTokens,
  formatUsd,
  gapUnits,
  groupLabel,
  harnessLabel,
  harnessOptions,
  initialTurn,
  interpolateCurve,
  modelColorsOf,
  niceTicks,
  sankeyLayout,
  segmentEdges,
  turnSlots,
  utilityWaterfall,
  waterfallDomain,
} from './routingMemoryLayout'
import { sampleFleet, sampleSession, sampleSessions } from './routingMemorySample'
import type { TurnTrace } from './routingMemoryTypes'

const ISO = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$/

/** Every string in a value: the contract allows labels, ids and timestamps, never text. */
function strings(value: unknown, out: string[] = []): string[] {
  if (typeof value === 'string') out.push(value)
  else if (Array.isArray(value)) value.forEach((item) => strings(item, out))
  else if (value && typeof value === 'object')
    Object.values(value).forEach((item) => strings(item, out))
  return out
}

describe('routing-memory sample', () => {
  it('is deterministic and consistent with its own summary', () => {
    const view = sampleSession()
    expect(sampleSession()).toEqual(view)
    expect(view.summary.turns).toBe(view.turns.length)
    expect(view.summary.segments).toBe(view.segments.length)
    expect(view.summary.cost_usd.actual).toBeCloseTo(
      view.turns.reduce((sum, turn) => sum + turn.cost.total, 0),
      4,
    )
    expect(view.transitions.reduce((sum, link) => sum + link.count, 0)).toBe(view.turns.length - 1)
    for (const turn of view.turns) {
      expect(turn.cost.total).toBeCloseTo(
        turn.cost.uncached + turn.cost.cache_read + turn.cost.cache_write + turn.cost.output,
        4,
      )
      expect(turn.utilities[turn.chosen].u).toBe(
        Math.max(...Object.values(turn.utilities).map((terms) => terms.u)),
      )
    }
    expect(sampleSessions()[0].session_ref).toBe(view.summary.session_ref)
  })

  it('carries labels and numbers only, never conversation text', () => {
    for (const value of strings([sampleSession(), sampleSessions(), sampleFleet()])) {
      expect(ISO.test(value) || /^[\w.:|+-]{1,40}$/.test(value)).toBe(true)
    }
  })
})

describe('routing-memory layout', () => {
  it('gives idle gaps space, capped, and marks gaps past the cache TTL', () => {
    expect(gapUnits(30)).toBe(0)
    expect(gapUnits(600)).toBeGreaterThan(gapUnits(120))
    expect(gapUnits(86_400)).toBe(2.5)
    const view = sampleSession()
    const { slots, span } = turnSlots(view.turns)
    expect(slots[0].center).toBe(0.5)
    expect(slots.every((slot, index) => index === 0 || slot.center > slots[index - 1].center)).toBe(
      true,
    )
    expect(span).toBeCloseTo(slots[slots.length - 1].center + 0.5)
    // The 420 s and 1250 s gaps outlive the 300 s TTL; the 90 s one does not.
    expect(
      slots.filter((slot) => slot.idlePastTtl).map((slot) => view.turns[slot.index].gap_s),
    ).toEqual([420, 1250])
  })

  it('interpolates the warm-probability curve', () => {
    const curve: [number, number][] = [
      [0, 0.8],
      [300, 0.8],
      [600, 0.2],
    ]
    expect(interpolateCurve(curve, -5)).toBe(0.8)
    expect(interpolateCurve(curve, 450)).toBeCloseTo(0.5)
    expect(interpolateCurve(curve, 9000)).toBe(0.2)
    expect(interpolateCurve([], 10)).toBe(0)
  })

  it('builds the utility waterfall from quality down to u', () => {
    const turn = sampleSession().turns[3]
    const steps = utilityWaterfall(turn.utilities[turn.chosen])
    expect(steps[0].key).toBe('quality')
    expect(steps[0].value).toBeGreaterThan(0)
    expect(steps.slice(1).every((step) => step.value <= 0)).toBe(true)
    expect(steps[steps.length - 1].end).toBeCloseTo(turn.utilities[turn.chosen].u, 4)
  })

  it('zooms the waterfall axis only when every total sits well above zero', () => {
    const terms = {
      u: 2.4,
      quality: 2.45,
      tokens: 0.03,
      cache: 0.01,
      latency: 0.005,
      friction: 0.005,
      hysteresis: 0,
    }
    const zoomed = waterfallDomain(utilityWaterfall(terms), terms.u, 2.3)
    expect(zoomed.broken).toBe(true)
    expect(zoomed.floor).toBeGreaterThan(2)
    expect(zoomed.floor).toBeLessThan(2.3)
    expect(zoomed.ceil).toBeGreaterThan(2.45)
    const small = {
      u: 0.05,
      quality: 0.2,
      tokens: 0.1,
      cache: 0.03,
      latency: 0.01,
      friction: 0.01,
      hysteresis: 0,
    }
    const flat = waterfallDomain(utilityWaterfall(small), small.u, 0.04)
    expect(flat.broken).toBe(false)
    expect(flat.floor).toBeLessThanOrEqual(0)
  })

  it('lays the Sankey out so every band sits inside its nodes', () => {
    const { transitions } = sampleSession()
    const { left, right, links } = sankeyLayout(transitions, 260, 10)
    expect(left.reduce((sum, node) => sum + node.height, 0) + 10 * (left.length - 1)).toBeCloseTo(
      260,
    )
    expect(right.reduce((sum, node) => sum + node.value, 0)).toBe(
      transitions.reduce((sum, link) => sum + link.count, 0),
    )
    for (const link of links) {
      expect(link.y0).toBeGreaterThanOrEqual(link.from.y - 1e-9)
      expect(link.y0 + link.width).toBeLessThanOrEqual(link.from.y + link.from.height + 1e-9)
      expect(link.y1 + link.width).toBeLessThanOrEqual(link.to.y + link.to.height + 1e-9)
    }
  })

  it('counts moves between segments and finds the return', () => {
    const view = sampleSession()
    const edges = segmentEdges(view.turns)
    expect(edges).toHaveLength(4)
    expect(edges.filter((edge) => edge.returns)).toEqual([
      { from: 3, to: 1, count: 1, returns: true },
    ])
    expect(dominantStep(view.turns, 3)?.model).toBe('strong-model')
  })

  it('opens on the last decision that was not a keep, and colours models apart', () => {
    const view = sampleSession()
    expect(view.turns[initialTurn(view)].turn).toBe(17)
    const keep = {
      ...view,
      turns: view.turns.map((turn): TurnTrace => ({ ...turn, chosen: 'keep' })),
    }
    expect(initialTurn(keep)).toBe(view.turns.length - 1)
    const colors = modelColorsOf(view)
    expect([...colors.keys()]).toEqual(['fast-model', 'general-model', 'strong-model'])
    expect(new Set(colors.values()).size).toBe(3)
    expect(
      [...colors.values()].every((color) => (MODEL_PALETTE as readonly string[]).includes(color)),
    ).toBe(true)
    // Models never share a colour with an action.
    expect(
      [...colors.values()].some((color) => (PALETTE as readonly string[]).includes(color)),
    ).toBe(false)
  })

  it('formats money, tokens, durations and ticks', () => {
    expect(formatUsd(0)).toBe('$0')
    expect(formatUsd(0.00421)).toBe('$0.0042')
    expect(formatUsd(-1.5)).toBe('−$1.500')
    expect(formatUsd(12.345)).toBe('$12.35')
    expect(formatTokens(28400)).toBe('28.4K')
    expect(formatTokens(2_500_000)).toBe('2.50M')
    expect(formatDuration(45)).toBe('45 s')
    expect(formatDuration(420)).toBe('7 min')
    expect(formatDuration(7200)).toBe('2.0 h')
    expect(niceTicks(0, 1, 4)).toEqual([0, 0.25, 0.5, 0.75, 1])
    expect(niceTicks(1, 1)).toEqual([1])
  })

  it('names a missing harness or group, and leaves the sign off an unchanged cost', () => {
    expect(harnessLabel('')).toBe('no harness')
    expect(harnessLabel('codex')).toBe('codex')
    expect(groupLabel('')).toBe('none')
    expect(deltaLabel(0.098, 0.098)).toEqual({ text: '0%', tone: 'same' })
    expect(deltaLabel(1, 0)).toEqual({ text: '0%', tone: 'same' })
    expect(deltaLabel(0.8, 1)).toEqual({ text: '−20%', tone: 'better' })
    expect(deltaLabel(1.25, 1)).toEqual({ text: '+25%', tone: 'worse' })
  })

  it('offers the chosen harness, the fleet groups and the loaded ones, never an empty one', () => {
    const fleet = {
      switching: ['', 'opencode', 'codex'].map((group) => ({
        group,
        switch_rate_per_turn: 0,
        flap_rate_per_turn: 0,
        escalations_per_turn: 0,
      })),
    }
    expect(harnessOptions('', fleet, [{ harness: '' }, { harness: 'claude_code' }])).toEqual([
      'opencode',
      'codex',
      'claude_code',
    ])
    expect(harnessOptions('openclaw', null, [])).toEqual(['openclaw'])
  })
})

describe('routing-memory API', () => {
  it('builds the Router URLs through the Dashboard gateway', () => {
    expect(sessionsUrl()).toBe(
      '/api/router/api/v1/observability/routing-memory/sessions?sort=last_at&limit=50',
    )
    expect(sessionsUrl({ harness: 'codex', minTurns: 5, cursor: 'c1' })).toBe(
      '/api/router/api/v1/observability/routing-memory/sessions?harness=codex&min_turns=5&sort=last_at&limit=50&cursor=c1',
    )
    expect(sessionUrl('a/b')).toBe('/api/router/api/v1/observability/routing-memory/sessions/a%2Fb')
    expect(fleetUrl()).toBe(
      '/api/router/api/v1/observability/routing-memory/fleet?group_by=harness',
    )
  })

  it('reads JSON and tells a missing API from a failure', async () => {
    const fetcher = vi.fn().mockResolvedValueOnce(new Response('{"sessions":[]}', { status: 200 }))
    vi.stubGlobal('fetch', fetcher)
    await expect(fetchRoutingMemory('/x', 'sessions')).resolves.toEqual({ sessions: [] })
    fetcher.mockResolvedValueOnce(new Response('no', { status: 404, statusText: 'Not Found' }))
    const missing = await fetchRoutingMemory('/x', 'sessions').catch((error: unknown) => error)
    expect(missing).toBeInstanceOf(RoutingMemoryError)
    expect((missing as RoutingMemoryError).unavailable).toBe(true)
    fetcher.mockResolvedValueOnce(
      new Response('boom', { status: 500, statusText: 'Internal Server Error' }),
    )
    const failed = (await fetchRoutingMemory('/x', 'sessions').catch(
      (error: unknown) => error,
    )) as RoutingMemoryError
    expect(failed.unavailable).toBe(false)
    expect(failed.message).toBe('Could not load sessions: 500 Internal Server Error')
    vi.unstubAllGlobals()
  })

  it('names exported files after the chart and the session', () => {
    expect(exportFileName('Turn timeline', 'sample-6f1c2a', 'svg')).toBe(
      'routing-memory-turn-timeline-sample-6f1c2a.svg',
    )
    expect(exportFileName('Decision anatomy', 'ref/with spaces-turn-3', 'png')).toBe(
      'routing-memory-decision-anatomy-ref-with-spaces-turn-3.png',
    )
    expect(exportFileName('', '', 'svg')).toBe('routing-memory-chart-chart.svg')
  })
})
