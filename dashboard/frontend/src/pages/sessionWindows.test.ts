import { describe, expect, it } from 'vitest'

import { isRequestRange, RANGE_TEXT, REQUEST_RANGES } from './insightsRequestsData'
import {
  currentMinute,
  readSessionWindow,
  sessionWindowSince,
  SESSION_WINDOWS,
} from './sessionWindows'

describe('session windows', () => {
  it('offers the last day, week and month, and reads anything else as the last day', () => {
    expect(SESSION_WINDOWS.map((window) => window.value)).toEqual(['24h', '7d', '30d'])
    expect(readSessionWindow('7d')).toBe('7d')
    expect(readSessionWindow('all')).toBe('24h')
    expect(readSessionWindow(null)).toBe('24h')
  })

  it('starts a window on a whole minute, so one page load names one instant', () => {
    const minute = currentMinute(Date.parse('2026-12-14T02:30:59.900Z'))
    expect(sessionWindowSince('24h', minute)).toBe('2026-12-13T02:30:00.000Z')
    expect(sessionWindowSince('30d', minute)).toBe('2026-11-14T02:30:00.000Z')
  })

  it('gives the Requests tab the 30-day window too', () => {
    expect(REQUEST_RANGES.map((range) => range.value)).toEqual(['1h', '24h', '7d', '30d', 'all'])
    expect(isRequestRange('30d')).toBe(true)
    expect(RANGE_TEXT['30d']).toBe('in the last 30 days')
  })
})
