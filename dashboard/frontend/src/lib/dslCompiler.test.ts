import { afterEach, describe, expect, it, vi } from 'vitest'
import { dslCompiler } from './dslCompiler'
import { MAX_DSL_SOURCE_BYTES } from './dslSourceLimits'

describe('page-owned compiler transport', () => {
  afterEach(() => {
    dslCompiler.cancelPending()
    vi.unstubAllGlobals()
  })

  it('aborts requests on departure and preserves deduplication for the next visit', async () => {
    const signals: AbortSignal[] = []
    const resolve: Array<(value: Response) => void> = []
    vi.stubGlobal(
      'fetch',
      vi.fn(
        (_path, options: RequestInit) =>
          new Promise<Response>((yes, no) => {
            const signal = options.signal as AbortSignal
            signals.push(signal)
            resolve.push(yes)
            signal.addEventListener('abort', () => no(new DOMException('Cancelled', 'AbortError')))
          }),
      ),
    )
    const old = dslCompiler.compile('draft')
    const aborted = expect(old).rejects.toMatchObject({ name: 'AbortError' })
    dslCompiler.cancelPending()
    expect(signals[0].aborted).toBe(true)
    const current = dslCompiler.compile('draft')
    await aborted
    expect(dslCompiler.compile('draft')).toBe(current)
    expect(fetch).toHaveBeenCalledTimes(2)
    resolve[1](new Response(JSON.stringify({ yaml: 'current', diagnostics: [] })))
    await expect(current).resolves.toMatchObject({ yaml: 'current' })
  })

  it('refuses a source past the limit before uploading it', async () => {
    vi.stubGlobal('fetch', vi.fn())
    await expect(dslCompiler.decompile('x'.repeat(MAX_DSL_SOURCE_BYTES + 1))).rejects.toThrow(
      "larger than the editor's 8 MB limit",
    )
    expect(fetch).not.toHaveBeenCalled()
  })

  it("shows the server's explanation of a source it refuses", async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        Response.json(
          { error: 'source_too_large', message: 'The source is 9.0 MB, larger than the limit.' },
          { status: 413 },
        ),
      ),
    )
    await expect(dslCompiler.decompile('version: v0.5')).rejects.toThrow(
      'The source is 9.0 MB, larger than the limit.',
    )
  })

  it('revalidates the active config by its tag instead of downloading it again', async () => {
    const view = { dsl: 'ROUTE a {}', diagnostics: [], errorCount: 0, source: { hash: 'h', bytes: 1 } }
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(Response.json(view, { headers: { ETag: '"v1"' } }))
      .mockResolvedValueOnce(new Response(null, { status: 304 }))
    vi.stubGlobal('fetch', fetchMock)
    await expect(dslCompiler.active()).resolves.toMatchObject({ dsl: 'ROUTE a {}' })
    await expect(dslCompiler.active()).resolves.toMatchObject({ dsl: 'ROUTE a {}' })
    expect(fetchMock.mock.calls[0][0]).toBe('/api/dsl/active')
    expect((fetchMock.mock.calls[1][1] as RequestInit).headers).toMatchObject({ 'If-None-Match': '"v1"' })
  })
})
