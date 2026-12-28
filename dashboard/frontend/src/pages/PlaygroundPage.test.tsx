import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const auth = vi.hoisted(() => ({ user: null as null | { role: string; permissions: string[] } }))

vi.mock('../contexts/AuthContext', () => ({ useAuth: () => ({ user: auth.user }) }))
vi.mock('../components/ChatComponent', () => ({ default: () => <main>Chat with the router</main> }))

import PlaygroundPage from './PlaygroundPage'

const render = () =>
  renderToStaticMarkup(
    <MemoryRouter initialEntries={['/playground']}>
      <PlaygroundPage />
    </MemoryRouter>,
  )

describe('Playground by permission', () => {
  beforeEach(() => {
    auth.user = null
  })

  it('previews routes for an account without inference.run', () => {
    auth.user = { role: 'viewer', permissions: ['topology.read', 'routing.preview'] }
    const html = render()
    expect(html).toContain('Preview the route')
    expect(html).toContain('no model is called')
    expect(html).not.toContain('Chat with the router')
  })

  it('opens the chat for an account with inference.run', () => {
    auth.user = { role: 'read', permissions: ['inference.run', 'routing.preview'] }
    const html = render()
    expect(html).toContain('Chat with the router')
    expect(html).not.toContain('Preview the route')
  })
})
