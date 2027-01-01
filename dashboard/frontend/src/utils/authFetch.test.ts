import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  CSRF_HEADER_NAME,
  installAuthenticatedFetch,
  normalizeAuthToken,
  UNAUTHORIZED_EVENT,
} from './authFetch'

const ORIGIN = 'https://dashboard.example.test'

describe('auth token normalization', () => {
  it('normalizes bounded cookie-safe tokens', () => {
    expect(normalizeAuthToken(' header.payload.signature ')).toBe('header.payload.signature')
    expect(normalizeAuthToken('')).toBeNull()
    expect(normalizeAuthToken('header payload')).toBeNull()
    expect(normalizeAuthToken('header;payload')).toBeNull()
    expect(normalizeAuthToken(`header\npayload`)).toBeNull()
    expect(normalizeAuthToken('x'.repeat(8193))).toBeNull()
  })
})

describe('csrf header', () => {
  let originalFetch: ReturnType<typeof vi.fn>
  let dispatchEvent: ReturnType<typeof vi.fn>

  function install(cookie: string, status = 200, headers = new Headers()) {
    originalFetch = vi.fn().mockResolvedValue({ status, headers })
    dispatchEvent = vi.fn()
    vi.stubGlobal('window', {
      location: { origin: ORIGIN, protocol: 'https:' },
      fetch: originalFetch,
      open: () => null,
      dispatchEvent,
    })
    vi.stubGlobal('document', { cookie })
    installAuthenticatedFetch()
  }

  async function sentHeaders(input: RequestInfo | URL, init?: RequestInit): Promise<Headers> {
    await window.fetch(input, init)
    return originalFetch.mock.calls[0][1].headers as Headers
  }

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it.each(['POST', 'PUT', 'PATCH', 'DELETE'])('attaches the token on %s', async (method) => {
    install('vsr_csrf=csrf-token-value')

    const headers = await sentHeaders('/api/x', { method })

    expect(headers.get(CSRF_HEADER_NAME)).toBe('csrf-token-value')
  })

  it.each(['GET', 'HEAD'])('sends no token on %s', async (method) => {
    install('vsr_csrf=csrf-token-value')

    const headers = await sentHeaders('/api/x', { method })

    expect(headers.has(CSRF_HEADER_NAME)).toBe(false)
  })

  it('uppercases a lowercase method', async () => {
    install('vsr_csrf=csrf-token-value')

    const headers = await sentHeaders('/api/x', { method: 'post' })

    expect(headers.get(CSRF_HEADER_NAME)).toBe('csrf-token-value')
  })

  it('reads the method from a Request object with no init', async () => {
    install('vsr_csrf=csrf-token-value')

    const headers = await sentHeaders(new Request(`${ORIGIN}/api/x`, { method: 'POST' }))

    expect(headers.get(CSRF_HEADER_NAME)).toBe('csrf-token-value')
  })

  it('lets init.method override a Request object', async () => {
    install('vsr_csrf=csrf-token-value')

    const headers = await sentHeaders(new Request(`${ORIGIN}/api/x`, { method: 'GET' }), {
      method: 'POST',
    })

    expect(headers.get(CSRF_HEADER_NAME)).toBe('csrf-token-value')
  })

  it('sends nothing cross-origin', async () => {
    install('vsr_csrf=csrf-token-value')

    const headers = await sentHeaders('https://other.example/x', { method: 'POST' })

    expect(headers.has(CSRF_HEADER_NAME)).toBe(false)
  })

  it('sends nothing on an unprotected path', async () => {
    install('vsr_csrf=csrf-token-value')

    const headers = await sentHeaders('/login', { method: 'POST' })

    expect(headers.has(CSRF_HEADER_NAME)).toBe(false)
  })

  it('still sends the request when the cookie is missing', async () => {
    install('other=1')

    const headers = await sentHeaders('/api/x', { method: 'POST' })

    expect(headers.has(CSRF_HEADER_NAME)).toBe(false)
    expect(originalFetch).toHaveBeenCalledTimes(1)
  })

  it('ignores an empty cookie value', async () => {
    install('vsr_csrf=')

    const headers = await sentHeaders('/api/x', { method: 'POST' })

    expect(headers.has(CSRF_HEADER_NAME)).toBe(false)
  })

  it('does not match a similarly named cookie', async () => {
    install('vsr_csrf_other=nope')

    const headers = await sentHeaders('/api/x', { method: 'POST' })

    expect(headers.has(CSRF_HEADER_NAME)).toBe(false)
  })

  it('parses the value out of several cookies', async () => {
    install('a=1; vsr_csrf=csrf-token-value; b=2')

    const headers = await sentHeaders('/api/x', { method: 'POST' })

    expect(headers.get(CSRF_HEADER_NAME)).toBe('csrf-token-value')
  })

  it('preserves a header the caller set', async () => {
    install('vsr_csrf=csrf-token-value')

    const headers = await sentHeaders('/api/x', {
      method: 'POST',
      headers: { [CSRF_HEADER_NAME]: 'caller-value' },
    })

    expect(headers.get(CSRF_HEADER_NAME)).toBe('caller-value')
  })

  // The wrapper's second job. Since #2465 there is no stored token to gate this on: a 401
  // from a protected path is itself the signal that the session cookie is gone.
  it('reports a 401 on a protected path', async () => {
    install('vsr_csrf=csrf-token-value', 401)

    await window.fetch('/api/x')

    expect(dispatchEvent).toHaveBeenCalledTimes(1)
    expect(dispatchEvent.mock.calls[0][0]).toMatchObject({ type: UNAUTHORIZED_EVENT })
  })

  it('shares concurrent config reads and still reports an expired session', async () => {
    install('')
    originalFetch.mockResolvedValueOnce(new Response('session expired', { status: 401 }))

    const responses = await Promise.all([
      window.fetch('/api/router/config/all'),
      window.fetch('/api/router/config/all'),
    ])

    expect(originalFetch).toHaveBeenCalledTimes(1)
    expect(responses.map((response) => response.status)).toEqual([401, 401])
    expect(await Promise.all(responses.map((response) => response.text()))).toEqual([
      'session expired',
      'session expired',
    ])
    expect(dispatchEvent).toHaveBeenCalledWith(expect.objectContaining({ type: UNAUTHORIZED_EVENT }))
  })

  it('ignores a 401 from an unprotected path', async () => {
    install('vsr_csrf=csrf-token-value', 401)

    await window.fetch('/login')

    expect(dispatchEvent).not.toHaveBeenCalled()
  })

  it('keeps the Dashboard session on a Playground upstream 401', async () => {
    install(
      'vsr_csrf=csrf-token-value',
      401,
      new Headers({ 'X-VSR-Playground-Error': 'upstream-unauthorized' }),
    )

    const response = await window.fetch('/api/router/v1/chat/completions', { method: 'POST' })

    expect(response.status).toBe(401)
    expect(dispatchEvent).not.toHaveBeenCalled()
  })

  it('reports an expired Dashboard session on the Playground route', async () => {
    install('', 401)

    await window.fetch('/api/router/v1/chat/completions', { method: 'POST' })

    expect(dispatchEvent).toHaveBeenCalledTimes(1)
  })

  it('does not honor the Playground marker on other routes', async () => {
    install('', 401, new Headers({ 'X-VSR-Playground-Error': 'upstream-unauthorized' }))

    await window.fetch('/api/router/v1/models')

    expect(dispatchEvent).toHaveBeenCalledTimes(1)
  })
})

// #2465 removed the four global URL patches. These assert they stay removed: each global
// must be the exact object it was before installAuthenticatedFetch() ran.
describe('browser transports are left alone', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('leaves window.open, WebSocket, EventSource and the iframe prototype untouched', () => {
    const open = () => null
    const WebSocketCtor = function () {} as unknown as typeof window.WebSocket
    const EventSourceCtor = function () {} as unknown as typeof window.EventSource
    const iframePrototype = { setAttribute() {} }
    const originalSetAttribute = iframePrototype.setAttribute

    vi.stubGlobal('window', {
      location: { origin: ORIGIN, protocol: 'https:' },
      fetch: vi.fn().mockResolvedValue({ status: 200 }),
      open,
      WebSocket: WebSocketCtor,
      EventSource: EventSourceCtor,
      HTMLIFrameElement: { prototype: iframePrototype },
    })
    vi.stubGlobal('document', { cookie: '' })

    installAuthenticatedFetch()

    expect(window.open).toBe(open)
    expect(window.WebSocket).toBe(WebSocketCtor)
    expect(window.EventSource).toBe(EventSourceCtor)
    expect(iframePrototype.setAttribute).toBe(originalSetAttribute)
    expect(Object.getOwnPropertyDescriptor(iframePrototype, 'src')).toBeUndefined()
  })
})

describe('base path', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('sends same-origin requests made by path under the base path', async () => {
    const originalFetch = vi.fn().mockResolvedValue({ status: 200 })
    vi.stubGlobal('window', {
      location: { origin: ORIGIN, protocol: 'https:' },
      fetch: originalFetch,
      open: () => null,
      dispatchEvent: vi.fn(),
    })
    vi.stubGlobal('document', {
      cookie: '',
      querySelector: (selector: string) =>
        selector === 'base' ? { getAttribute: () => '/vllm-sr/' } : null,
    })
    installAuthenticatedFetch()

    await window.fetch('/api/settings')
    await window.fetch('/vllm-sr/api/settings')
    await window.fetch('https://elsewhere.example/api/x')
    await window.fetch(new URL('/api/status', ORIGIN))

    expect(originalFetch.mock.calls.map(([input]) => String(input))).toEqual([
      '/vllm-sr/api/settings',
      '/vllm-sr/api/settings',
      'https://elsewhere.example/api/x',
      `${ORIGIN}/vllm-sr/api/status`,
    ])
  })
})
