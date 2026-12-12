import type {
  ActiveDSLCompiled,
  ActiveDSLView,
  CompileResult,
  ValidateResult,
  ParseASTResult,
  DecompileResult,
  FormatResult,
} from '@/types/dsl'
import { withRequestTimeout } from '@/utils/boundedRequest'
import { MAX_DSL_SOURCE_BYTES } from './dslSourceLimits'

// The Dashboard uses the Go compiler already bundled in its backend. Authoring
// no longer waits for a multi-megabyte browser compiler download.
const pending = new Map<string, { promise: Promise<unknown>; controller: AbortController }>()

const REQUEST_TIMEOUT_MS = 15_000
// An upload over a slow link still gets the time it needs.
const SLOWEST_UPLOAD_BYTES_PER_SECOND = 32 * 1024
// The first open of a large configuration builds its view on the server.
const ACTIVE_VIEW_TIMEOUT_MS = 120_000

const megabytes = (bytes: number) => (bytes / (1024 * 1024)).toFixed(1)

async function requestFailure(response: Response): Promise<Error> {
  if (response.status === 413) {
    try {
      const refusal = (await response.json()) as { message?: string }
      if (refusal.message) return new Error(refusal.message)
    } catch {
      // Not the editor's own answer: say what the limit is.
    }
    return new Error(
      `The source is larger than the editor's ${MAX_DSL_SOURCE_BYTES / (1024 * 1024)} MB limit.`,
    )
  }
  return new Error(`Compiler request failed (HTTP ${response.status}).`)
}

function request<T>(operation: string, source: string): Promise<T> {
  const key = `${operation}\0${source}`
  const existing = pending.get(key)
  if (existing) return existing.promise as Promise<T>
  const bytes = new TextEncoder().encode(source).length
  if (bytes > MAX_DSL_SOURCE_BYTES) {
    return Promise.reject(
      new Error(
        `The source is ${megabytes(bytes)} MB, larger than the editor's ${MAX_DSL_SOURCE_BYTES / (1024 * 1024)} MB limit.`,
      ),
    )
  }
  const controller = new AbortController()
  const promise = withRequestTimeout(
    async (signal) => {
      const response = await fetch(`/api/dsl/${operation}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source }),
        signal,
      })
      if (!response.ok) throw await requestFailure(response)
      return (await response.json()) as T
    },
    controller.signal,
    REQUEST_TIMEOUT_MS + Math.ceil((bytes / SLOWEST_UPLOAD_BYTES_PER_SECOND) * 1000),
  ).finally(() => {
    if (pending.get(key)?.promise === promise) pending.delete(key)
  })
  pending.set(key, { promise, controller })
  return promise
}

// The last view of the active configuration stays in memory and is
// revalidated by its entity tag, so an unchanged configuration is not
// downloaded again.
const activeViews = new Map<string, { etag: string; value: unknown }>()

function active<T>(
  path: string,
  signal?: AbortSignal,
  read: (response: Response) => Promise<T> = (response) => response.json() as Promise<T>,
): Promise<T> {
  return withRequestTimeout(
    async (timeoutSignal) => {
      const held = activeViews.get(path)
      const response = await fetch(path, {
        headers: held ? { 'If-None-Match': held.etag } : {},
        cache: 'no-store',
        signal: timeoutSignal,
      })
      if (response.status === 304 && held) return held.value as T
      if (!response.ok) {
        throw new Error(`The active config could not be loaded (HTTP ${response.status}).`)
      }
      const value = await read(response)
      const etag = response.headers.get('ETag')
      if (etag) activeViews.set(path, { etag, value })
      return value
    },
    signal,
    ACTIVE_VIEW_TIMEOUT_MS,
  )
}

export const dslCompiler = {
  cancelPending() {
    pending.forEach(({ controller }) => controller.abort())
    pending.clear()
  },
  async init(): Promise<void> {
    await request<ValidateResult>('validate', '')
  },
  compile: (source: string) => request<CompileResult>('compile', source),
  validate: (source: string) => request<ValidateResult>('validate', source),
  parseAST: (source: string) => request<ParseASTResult>('parse', source),
  decompile: (source: string) => request<DecompileResult>('decompile', source),
  format: (source: string) => request<FormatResult>('format', source),
  /** The active configuration as DSL, decompiled and parsed on the server. */
  active: (signal?: AbortSignal) => active<ActiveDSLView>('/api/dsl/active', signal),
  /** The compile of the active configuration's DSL, for the YAML view. */
  activeCompiled: (signal?: AbortSignal) =>
    active<ActiveDSLCompiled>('/api/dsl/active/compiled', signal),
  /** The active configuration's own YAML. */
  activeYaml: (signal?: AbortSignal) =>
    active<string>('/api/router/config/yaml', signal, (response) => response.text()),
}
