import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  clearAuthenticatedCaches,
  guardAuthenticatedCache,
  registerAuthenticatedCache,
} from './authenticatedCache'
import { clearDashboardObservations } from './dashboardObservationCache'

describe('authenticated cache boundary', () => {
  afterEach(() => {
    clearDashboardObservations()
    vi.unstubAllGlobals()
  })

  it('clears every registered authenticated cache in the same generation', () => {
    const first = vi.fn()
    const second = vi.fn()
    const stopFirst = registerAuthenticatedCache(first)
    const stopSecond = registerAuthenticatedCache(second)

    clearAuthenticatedCaches()

    expect(first).toHaveBeenCalledTimes(1)
    expect(second).toHaveBeenCalledTimes(1)
    stopFirst()
    stopSecond()
  })

  it('rejects an answer that settles after the authenticated generation changed', async () => {
    let resolve: (value: string) => void = () => undefined
    const pending = new Promise<string>((done) => {
      resolve = done
    })
    const guarded = guardAuthenticatedCache(pending)

    clearAuthenticatedCaches()
    resolve('previous identity')

    await expect(guarded).rejects.toMatchObject({ name: 'AbortError' })
  })
})
