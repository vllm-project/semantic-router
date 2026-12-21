import { describe, expect, it } from 'vitest'

import { isRequestRange, RANGE_TEXT, REQUEST_RANGES } from './insightsRequestsData'
import { readSessionWindow, sessionWindowHolding, SESSION_WINDOWS } from './sessionWindows'

describe('session windows', () => {
  it('offers the last day, week and month, and reads anything else as the last day', () => {
    expect(SESSION_WINDOWS.map((window) => window.value)).toEqual(['24h', '7d', '30d'])
    expect(readSessionWindow('7d')).toBe('7d')
    expect(readSessionWindow('all')).toBe('24h')
    expect(readSessionWindow(null)).toBe('24h')
  })

  it('picks the shortest window that still holds a time, clear of its edge', () => {
    const now = Date.parse('2026-12-14T02:30:00Z')
    expect(sessionWindowHolding('2026-12-14T01:00:00Z', now)).toBe('24h')
    expect(sessionWindowHolding('2026-12-13T02:00:00Z', now)).toBe('7d')
    expect(sessionWindowHolding('2026-12-01T00:00:00Z', now)).toBe('30d')
    expect(sessionWindowHolding('2026-10-01T00:00:00Z', now)).toBe('30d')
    expect(sessionWindowHolding('', now)).toBe('30d')
  })

  it('gives the Requests tab the 30-day window too', () => {
    expect(REQUEST_RANGES.map((range) => range.value)).toEqual(['1h', '24h', '7d', '30d', 'all'])
    expect(isRequestRange('30d')).toBe(true)
    expect(RANGE_TEXT['30d']).toBe('in the last 30 days')
  })
})
