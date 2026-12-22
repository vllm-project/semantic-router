import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it } from 'vitest'

import { TooltipProvider } from '../ui'
import RoutingMemoryAnatomy from './RoutingMemoryAnatomy'
import RoutingMemoryFleet from './RoutingMemoryFleet'
import { TransitionSankey } from './RoutingMemoryGraph'
import RoutingMemoryTimeline from './RoutingMemoryTimeline'
import { initialTurn, modelColorsOf } from './routingMemoryLayout'
import { sampleFleet, sampleSession } from './routingMemorySample'
import type { SessionView } from './routingMemoryTypes'

/** A session as the Router sends it before the session policy scores turns. */
function unscored(): SessionView {
  const view = sampleSession()
  return {
    ...view,
    turns: view.turns.map((turn, index) => ({
      ...turn,
      utilities: {},
      chosen: '',
      margin: 0,
      hysteresis_band: null,
      continuity: index === 2 ? {} : turn.continuity,
      feedback: index === 2 ? {} : turn.feedback,
      confidence: index === 2 ? 0 : turn.confidence,
      source: index === 2 ? 'fallback' : turn.source,
      role: index === 3 ? '' : turn.role,
      deterministic: { ...turn.deterministic, test: 'none' },
    })),
  }
}

const html = (node: React.ReactNode) =>
  renderToStaticMarkup(
    <MemoryRouter>
      <TooltipProvider>{node}</TooltipProvider>
    </MemoryRouter>,
  )

describe('routing memory before the session policy scores turns', () => {
  it('draws the timeline without utilities, answers or tests', () => {
    const view = unscored()
    const out = html(
      <RoutingMemoryTimeline
        view={view}
        modelColors={modelColorsOf(view)}
        selected={2}
        onSelect={() => undefined}
      />,
    )
    expect(out).toContain('the session policy has not scored these turns')
    expect(out).toContain('>unknown<')
    expect(out).not.toContain('NaN')
    expect(out).not.toContain('Infinity')
  })

  it('opens on the last turn and says once why it is not scored, with no anatomy column', () => {
    const view = unscored()
    expect(initialTurn(view)).toBe(view.turns.length - 1)
    const out = html(<RoutingMemoryAnatomy turn={view.turns[2]} next={view.turns[3]} scope="s" />)
    expect(out).toContain('Not scored')
    expect(out).toContain('aria-label="Not scored: No actions to score"')
    expect(out).toContain('>no_actions<')
    expect(out).not.toContain('Decision anatomy')
    expect(out).toContain('@[40rem]:grid-cols-2')
    expect(out).toContain(
      'No continuity or feedback answer. A conversation cue stood in for a missing answer.',
    )
    expect(out).not.toContain('Margin over keep')
    expect(out).not.toContain('NaN')
  })

  it('says what an empty fleet window has instead of drawing bare axes', () => {
    const fleet = sampleFleet()
    const out = html(
      <RoutingMemoryFleet
        fleet={{
          ...fleet,
          stickiness: fleet.stickiness.map((row) => ({
            ...row,
            savings_usd_p50: 0,
            savings_usd_p90: 0,
          })),
          switching: [
            { group: '', switch_rate_per_turn: 0, flap_rate_per_turn: 0, escalations_per_turn: 0 },
          ],
          calibration: [],
          regret: [],
          fallbacks_rate: 1,
        }}
      />,
    )
    expect(out).toContain('No cache savings in this window')
    expect(out).toContain('No switches, escalations or flaps in this window')
    expect(out).toContain('Groups: API client')
    expect(out).toContain('No judged answers yet')
    expect(out).toContain('No turns with both arms known yet')
  })

  it('breaks a utility line where the action was not offered, and dots a lone value', () => {
    const view = sampleSession()
    const missing = new Set([5, 6, 7, 8, 11, 13])
    const gapped: SessionView = {
      ...view,
      turns: view.turns.map((turn, index) => {
        if (!missing.has(index)) return turn
        const utilities = { ...turn.utilities }
        delete utilities.model_up
        return { ...turn, utilities }
      }),
    }
    const out = html(
      <RoutingMemoryTimeline
        view={gapped}
        modelColors={modelColorsOf(gapped)}
        selected={0}
        onSelect={() => undefined}
      />,
    )
    // model_up's line: turns 1–5, 10–11 and 15–20 as three runs, turn 13 alone as a dot.
    const group = out.match(
      /<g stroke="#D55E00" fill="#D55E00"><path d="([^"]*)"[^>]*><\/path>(.*?)<\/g>/,
    )
    expect(group).not.toBeNull()
    expect(group?.[1].match(/M/g)).toHaveLength(3)
    expect(group?.[2].match(/<circle/g)).toHaveLength(1)
  })

  it('explains a session with no moves between steps', () => {
    const view = sampleSession()
    const one = { ...view, turns: view.turns.slice(0, 1), transitions: [] }
    const out = html(<TransitionSankey view={one} modelColors={modelColorsOf(one)} />)
    expect(out).toContain('No moves between steps yet')
    expect(out).toContain('this session has one')
  })
})
