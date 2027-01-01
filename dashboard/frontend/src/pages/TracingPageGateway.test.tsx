import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

import { TooltipProvider } from '../ui'
import TracingPage from './TracingPage'

const state = vi.hoisted(() => ({ gateway: 'envoy' as 'standalone' | 'envoy' }))

vi.mock('../contexts/ReadonlyContext', () => ({ useReadonly: () => ({ gateway: state.gateway }) }))
vi.mock('./useJaegerTraces', async (importOriginal) => ({
  ...(await importOriginal<typeof import('./useJaegerTraces')>()),
  useRouterTracingConfig: () => null,
  useJaegerRead: () => ({ data: null, error: null, loading: true, refresh: () => undefined }),
}))

const render = () =>
  renderToStaticMarkup(
    <MemoryRouter>
      <TooltipProvider>
        <TracingPage />
      </TooltipProvider>
    </MemoryRouter>,
  )

describe('TracingPage header', () => {
  it('names Envoy only when the Router sits behind it', () => {
    state.gateway = 'standalone'
    expect(render()).toContain('Follow each request through the Router and the model backends')
    expect(render()).not.toContain('Envoy')
    state.gateway = 'envoy'
    expect(render()).toContain('Follow each request through Envoy, the Router')
  })
})
