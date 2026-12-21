// Auth plumbing. The session credential is an HttpOnly cookie (vsr_session) the browser
// attaches to same-origin requests itself, so nothing here holds or forwards it: the
// wrapper attaches the CSRF token to writes and reports Dashboard session expiry.
// #2465 removed the localStorage copy, the ?authToken= rewriting and four global patches.

import { appBasePath, withBasePath } from './basePath'

const UNAUTHORIZED_EVENT = 'vsr-auth-unauthorized'
const MAX_AUTH_TOKEN_LENGTH = 8192
const UNSAFE_AUTH_TOKEN_CHARS = /[\s;]/
const CSRF_COOKIE_NAME = 'vsr_csrf'
const CSRF_HEADER_NAME = 'X-CSRF-Token'
const UNSAFE_METHODS = new Set(['POST', 'PUT', 'PATCH', 'DELETE'])
const PLAYGROUND_CHAT_PATH = '/api/router/v1/chat/completions'

function isPlaygroundUpstreamUnauthorized(url: URL | null, response: Response): boolean {
  return (
    (url?.pathname === PLAYGROUND_CHAT_PATH ||
      url?.pathname === withBasePath(PLAYGROUND_CHAT_PATH)) &&
    response.headers.get('X-VSR-Playground-Error') === 'upstream-unauthorized'
  )
}

type WrappedFetch = typeof window.fetch & {
  __vsrAuthWrapped?: boolean
}

function getRequestUrl(input: RequestInfo | URL): URL | null {
  if (typeof window === 'undefined') {
    return null
  }

  if (input instanceof URL) {
    return input
  }

  if (typeof input === 'string') {
    return new URL(input, window.location.origin)
  }

  if (input instanceof Request) {
    return new URL(input.url, window.location.origin)
  }

  return null
}

function hasCompatibleOrigin(url: URL | null): boolean {
  if (!url || typeof window === 'undefined') {
    return false
  }

  const current = new URL(window.location.origin)
  const compatibleProtocols = new Set([current.protocol])

  if (current.protocol === 'http:') {
    compatibleProtocols.add('ws:')
  }
  if (current.protocol === 'https:') {
    compatibleProtocols.add('wss:')
  }

  if (url.host !== current.host) {
    return false
  }

  return compatibleProtocols.has(url.protocol)
}

function isProtectedPath(url: URL | null): boolean {
  if (!url || !hasCompatibleOrigin(url)) {
    return false
  }

  const base = appBasePath()
  const path =
    base && url.pathname.startsWith(`${base}/`) ? url.pathname.slice(base.length) : url.pathname
  return path.startsWith('/api/') || path.startsWith('/embedded/')
}

// Not HttpOnly, unlike vsr_session: the page has to read it, and it is not a credential on
// its own. Read fresh every time, because it changes at each login. See #2465.
function readCSRFToken(): string | null {
  if (typeof document === 'undefined') {
    return null
  }

  const prefix = `${CSRF_COOKIE_NAME}=`
  for (const part of document.cookie.split(';')) {
    const entry = part.trim()
    if (entry.startsWith(prefix)) {
      return entry.slice(prefix.length).trim() || null
    }
  }
  return null
}

// init.method wins over a Request's own, matching fetch(request, {method}) semantics.
function requestMethod(input: RequestInfo | URL, init?: RequestInit): string {
  const method = init?.method ?? (input instanceof Request ? input.method : 'GET')
  return method.toUpperCase()
}

// Nothing stores tokens now; AuthContext.login still sanity-checks the login response.
export function normalizeAuthToken(token: string | null | undefined): string | null {
  if (typeof token !== 'string') {
    return null
  }

  const next = token.trim()
  if (
    !next ||
    next.length > MAX_AUTH_TOKEN_LENGTH ||
    UNSAFE_AUTH_TOKEN_CHARS.test(next) ||
    hasControlCharacter(next)
  ) {
    return null
  }

  return next
}

function hasControlCharacter(value: string): boolean {
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index)
    if (code < 32 || code === 127) {
      return true
    }
  }
  return false
}

export function notifyUnauthorized(): void {
  if (typeof window === 'undefined') {
    return
  }

  window.dispatchEvent(new CustomEvent(UNAUTHORIZED_EVENT))
}

// underBasePath sends a same-origin request made by root-relative path to
// the dashboard's base path, so every API call stays under the dashboard when
// it is served behind a reverse proxy at a prefix.
function underBasePath(input: RequestInfo | URL): RequestInfo | URL {
  if (typeof input === 'string') {
    return withBasePath(input)
  }
  const url = getRequestUrl(input)
  if (!url || url.origin !== window.location.origin) {
    return input
  }
  const path = withBasePath(url.pathname)
  if (path === url.pathname) {
    return input
  }
  const target = new URL(`${path}${url.search}${url.hash}`, url.origin)
  return input instanceof Request ? new Request(target, input) : target
}

// Reads several components make on arrival, which can be megabytes at fleet scale. Concurrent GETs share one
// download; each caller gets its own Response, and aborting one stops only that caller's wait.
const SHARED_READS = new Set(['/api/router/config/all', '/api/router/config/global'])
const inflightReads = new Map<string, Promise<{ body: ArrayBuffer; init: ResponseInit }>>()
const NULL_BODY_STATUSES = new Set([101, 204, 205, 304])

function abortError(signal: AbortSignal): unknown {
  return signal.reason ?? new DOMException('The operation was aborted.', 'AbortError')
}

export function sharedRead(
  key: string,
  start: () => Promise<Response>,
  signal?: AbortSignal | null,
): Promise<Response> {
  if (signal?.aborted) return Promise.reject(abortError(signal))
  let shared = inflightReads.get(key)
  if (!shared) {
    shared = start()
      .then(async (response) => ({
        body: await response.arrayBuffer(),
        init: {
          status: response.status,
          statusText: response.statusText,
          headers: response.headers,
        },
      }))
      .finally(() => inflightReads.delete(key))
    inflightReads.set(key, shared)
  }
  const own = shared.then(
    ({ body, init }) =>
      new Response(NULL_BODY_STATUSES.has(init.status ?? 200) ? null : body.slice(0), init),
  )
  if (!signal) return own
  return new Promise<Response>((resolve, reject) => {
    const onAbort = () => reject(abortError(signal))
    signal.addEventListener('abort', onAbort, { once: true })
    own.then(resolve, reject).finally(() => signal.removeEventListener('abort', onAbort))
  })
}

export function installAuthenticatedFetch(): void {
  if (typeof window === 'undefined' || typeof window.fetch !== 'function') {
    return
  }

  const currentFetch = window.fetch as WrappedFetch
  if (currentFetch.__vsrAuthWrapped) {
    return
  }

  const originalFetch = window.fetch.bind(window)
  const wrappedFetch: WrappedFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = getRequestUrl(input)
    const protectedPath = isProtectedPath(url)
    const headers = input instanceof Request ? new Headers(input.headers) : new Headers()
    new Headers(init?.headers).forEach((value, key) => {
      headers.set(key, value)
    })

    // With no cookie, send anyway and let the server answer 403.
    if (
      UNSAFE_METHODS.has(requestMethod(input, init)) &&
      protectedPath &&
      !headers.has(CSRF_HEADER_NAME)
    ) {
      const csrfToken = readCSRFToken()
      if (csrfToken) {
        headers.set(CSRF_HEADER_NAME, csrfToken)
      }
    }

    const shareable =
      protectedPath &&
      url !== null &&
      !(input instanceof Request) &&
      requestMethod(input, init) === 'GET' &&
      SHARED_READS.has(url.pathname)
    const response = shareable
      ? await sharedRead(
          `${url.pathname}${url.search}`,
          () => originalFetch(underBasePath(input), { ...init, headers, signal: undefined }),
          init?.signal,
        )
      : await originalFetch(underBasePath(input), { ...init, headers })
    if (
      protectedPath &&
      response.status === 401 &&
      !isPlaygroundUpstreamUnauthorized(url, response)
    ) {
      notifyUnauthorized()
    }

    return response
  }) as WrappedFetch

  wrappedFetch.__vsrAuthWrapped = true
  window.fetch = wrappedFetch
}

export { CSRF_COOKIE_NAME, CSRF_HEADER_NAME, UNAUTHORIZED_EVENT }
