import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

import { TooltipProvider } from '../ui'
import RoutingMemoryPage from './RoutingMemoryPage'
import { RoutingMemoryError } from './routingMemoryApi'

const state = vi.hoisted(() => ({ calls: [] as (string | null)[], error: null as Error | null }))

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

describe('RoutingMemoryPage', () => {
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
    expect(state.calls).toContain(
      '/api/router/api/v1/observability/routing-memory/sessions?sort=last_at&limit=50',
    )
  })

  it('passes the harness and length filters to the Router', () => {
    render('/observe/routing-memory?harness=codex&min_turns=20')
    expect(state.calls).toContain(
      '/api/router/api/v1/observability/routing-memory/sessions?harness=codex&min_turns=20&sort=last_at&limit=50',
    )
  })

  it('reads the fleet view when asked for it', () => {
    const html = render('/observe/routing-memory?view=fleet&sample=1')
    expect(html).toContain('Answer calibration')
    expect(html).toContain('Stickiness savings by session length')
  })
})
