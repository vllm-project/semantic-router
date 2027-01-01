import { afterEach, describe, expect, it, vi } from 'vitest'

import { clearAuthenticatedCaches } from '../utils/authenticatedCache'
import { loadRun } from './insightsRunCache'
import type { RunResponse } from './insightsRunTypes'

const run = (prompt: string): RunResponse => ({
  object: 'router_replay.run',
  run: {
    session_id: 'key_scope:session-a',
    session_name: prompt,
    prompt,
    started_at: '2026-11-19T02:36:38Z',
    ended_at: '2026-11-19T02:36:42Z',
    duration_ms: 4_000,
    calls: 0,
    agents: [],
    models: [],
    outcome: { status: 'answered', tool_results: 0, tool_failures: 0 },
    cost: {
      unpriced_records: 0,
      unpriced_router_calls: 0,
      prompt_tokens: 0,
      completion_tokens: 0,
    },
  },
  calls: [],
})

describe('Insights run cache', () => {
  afterEach(() => {
    clearAuthenticatedCaches()
    vi.unstubAllGlobals()
  })

  it('reuses a run inside one authenticated snapshot and clears it for the next one', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(Response.json(run('admin prompt')))
      .mockResolvedValueOnce(Response.json(run('viewer response')))
    vi.stubGlobal('fetch', fetchMock)

    await expect(loadRun('key_scope:session-a')).resolves.toMatchObject({
      run: { prompt: 'admin prompt' },
    })
    await expect(loadRun('key_scope:session-a')).resolves.toMatchObject({
      run: { prompt: 'admin prompt' },
    })
    expect(fetchMock).toHaveBeenCalledTimes(1)

    clearAuthenticatedCaches()

    await expect(loadRun('key_scope:session-a')).resolves.toMatchObject({
      run: { prompt: 'viewer response' },
    })
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })

  it('does not return a response that started before the authenticated cache cleared', async () => {
    let release: (response: Response) => void = () => undefined
    const oldResponse = new Promise<Response>((resolve) => {
      release = resolve
    })
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockReturnValueOnce(oldResponse)
      .mockResolvedValueOnce(Response.json(run('viewer response')))
    vi.stubGlobal('fetch', fetchMock)

    const oldRun = loadRun('key_scope:session-a')
    clearAuthenticatedCaches()
    const currentRun = loadRun('key_scope:session-a')
    release(Response.json(run('admin prompt')))

    await expect(oldRun).rejects.toMatchObject({ name: 'AbortError' })
    await expect(currentRun).resolves.toMatchObject({
      run: { prompt: 'viewer response' },
    })
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })
})
