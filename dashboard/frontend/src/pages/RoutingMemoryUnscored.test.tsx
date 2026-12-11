import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it } from 'vitest'

import { TooltipProvider } from '../ui'
import RoutingMemoryAnatomy from './RoutingMemoryAnatomy'
import RoutingMemoryTimeline from './RoutingMemoryTimeline'
import { initialTurn, modelColorsOf } from './routingMemoryLayout'
import { sampleSession } from './routingMemorySample'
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

  it('opens on the last turn and explains the missing anatomy', () => {
    const view = unscored()
    expect(initialTurn(view)).toBe(view.turns.length - 1)
    const out = html(<RoutingMemoryAnatomy turn={view.turns[2]} scope="s" />)
    expect(out).toContain('not scored')
    expect(out).toContain('The session policy has not scored this turn')
    expect(out).toContain('No answer: the deterministic fallback decided.')
    expect(out).not.toContain('NaN')
  })
})
