import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { TooltipProvider } from '../ui'
import RoutingMemoryPage from './RoutingMemoryPage'
import { RoutingMemoryError } from './routingMemoryApi'
import { sampleFleet, sampleSessions } from './routingMemorySample'

const state = vi.hoisted(() => ({
  calls: [] as (string | null)[],
  error: null as Error | null,
  answers: {} as Record<string, unknown>,
}))

vi.mock('./routingMemoryApi', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./routingMemoryApi')>()
  return {
    ...actual,
    useRoutingMemoryResource: (
      url: string | null,
      label: string,
      sample: (() => unknown) | null,
    ) => {
      state.calls.push(url)
      if (sample) return { data: sample(), error: null, loading: false, refresh: () => undefined }
      if (url && state.error)
        return { data: null, error: state.error, loading: false, refresh: () => undefined }
      const answer = url ? Object.entries(state.answers).find(([path]) => url.includes(path)) : null
      if (answer) return { data: answer[1], error: null, loading: false, refresh: () => undefined }
      return { data: null, error: null, loading: url !== null, refresh: () => undefined, label }
    },
  }
})

function render(path: string) {
  state.calls = []
  return renderToStaticMarkup(
    <MemoryRouter initialEntries={[path]}>
      <TooltipProvider>
        <RoutingMemoryPage />
      </TooltipProvider>
    </MemoryRouter>,
  )
}

const SESSIONS = '/api/router/api/v1/observability/routing-memory/sessions'
const FLEET = '/api/router/api/v1/observability/routing-memory/fleet'
// 02:30 on Dec 14: the default window starts a day before that minute.
const LAST_DAY = encodeURIComponent('2026-12-13T02:30:00.000Z')

describe('RoutingMemoryPage', () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['Date'] })
    vi.setSystemTime(new Date('2026-12-14T02:30:15Z'))
  })
  afterEach(() => vi.useRealTimers())

  it('draws a sample session without calling the Router', () => {
    const html = render('/observe/routing-memory?sample=1')
    expect(html).toContain('Routing memory')
    expect(html).toContain('Sample data')
    expect(html).toContain('Turn timeline')
    expect(html).toContain('Routing memory of 20 turns')
    expect(html).toContain('Cost against counterfactuals')
    expect(html).toContain('Download Turn timeline as PNG')
    expect(state.calls.every((url) => url === null)).toBe(true)
  })

  it('explains a Router without the routing-memory API', () => {
    state.error = new RoutingMemoryError('routing-memory sessions', 404, 'Not Found')
    const html = render('/observe/routing-memory')
    state.error = null
    expect(html).toContain('This Router does not serve routing memory')
    expect(html).toContain('Preview with sample data')
    expect(state.calls).toContain(`${SESSIONS}?since=${LAST_DAY}&sort=last_at&limit=50`)
  })

  it('passes the harness and length filters to the Router', () => {
    render('/observe/routing-memory?harness=codex&min_turns=20')
    expect(state.calls).toContain(
      `${SESSIONS}?since=${LAST_DAY}&harness=codex&min_turns=20&sort=last_at&limit=50`,
    )
  })

  it('reads sessions and the fleet over the window a URL names, the last day by default', () => {
    render('/observe/routing-memory?range=7d')
    expect(state.calls).toContain(
      `${SESSIONS}?since=${encodeURIComponent('2026-12-07T02:30:00.000Z')}&sort=last_at&limit=50`,
    )
    render('/observe/routing-memory?view=fleet&range=30d')
    expect(state.calls).toContain(
      `${FLEET}?group_by=harness&since=${encodeURIComponent('2026-11-14T02:30:00.000Z')}`,
    )
    render('/observe/routing-memory?view=fleet&range=all')
    expect(state.calls).toContain(`${FLEET}?group_by=harness&since=${LAST_DAY}`)
  })

  it('stamps when the Router last refreshed its scan, and nothing for a Router without one', () => {
    state.answers = {
      '/sessions?': { sessions: [], next_cursor: null, refreshed_at: '2026-12-14T02:27:00Z' },
    }
    expect(render('/observe/routing-memory')).toContain('Refreshed 3m ago')
    state.answers = { '/sessions?': { sessions: [], next_cursor: null } }
    expect(render('/observe/routing-memory')).not.toContain('Refreshed')
    state.answers = {}
  })

  it('reads the fleet view when asked for it', () => {
    const html = render('/observe/routing-memory?view=fleet&sample=1')
    expect(html).toContain('Answer calibration')
    expect(html).toContain('Stickiness savings by session length')
  })

  it('keeps the filters when they match nothing, so they can be cleared', () => {
    state.answers = { '/sessions?': { sessions: [], next_cursor: null } }
    const html = render('/observe/routing-memory?min_turns=20')
    state.answers = {}
    expect(html).toContain('No session in the last 24 hours matches these filters.')
    expect(html).toContain('Any length')
    expect(html).toContain('All harnesses')
  })

  it('names a missing harness, leaves the sign off an unchanged cost and pages on', () => {
    const [first] = sampleSessions()
    state.answers = {
      '/sessions?': {
        sessions: [
          {
            ...first,
            harness: '',
            cost_usd: { ...first.cost_usd, always_best: first.cost_usd.actual },
          },
        ],
        next_cursor: '50',
      },
      '/fleet?': {
        ...sampleFleet(),
        switching: [
          { group: '', switch_rate_per_turn: 0, flap_rate_per_turn: 0, escalations_per_turn: 0 },
          {
            group: 'opencode',
            switch_rate_per_turn: 0,
            flap_rate_per_turn: 0,
            escalations_per_turn: 0,
          },
        ],
      },
    }
    const html = render('/observe/routing-memory')
    state.answers = {}
    expect(html).toContain('API client')
    expect(html).toContain('>0%<')
    expect(html).toContain('Load more')
  })

  it('waits for the list and the session before reading the fleet for harnesses', () => {
    const [first] = sampleSessions()
    state.answers = { '/sessions?': { sessions: [first], next_cursor: null } }
    render('/observe/routing-memory')
    state.answers = {}
    expect(state.calls.some((url) => url?.includes('/sessions?'))).toBe(true)
    expect(state.calls.some((url) => url?.includes('/fleet?'))).toBe(false)
  })
})
