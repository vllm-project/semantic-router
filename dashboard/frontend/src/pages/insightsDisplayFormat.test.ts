import { describe, expect, it } from 'vitest'

import { formatLatency, requestStatusText } from './insightsDisplayFormat'

describe('requestStatusText', () => {
  it('shows the HTTP status of a request that ended the way it says', () => {
    expect(requestStatusText(200, { successful: true, state: 'completed' })).toEqual({
      text: '200',
      code: true,
    })
    expect(requestStatusText(502, { successful: false, state: 'failed' })).toEqual({
      text: '502',
      code: true,
    })
  })

  it('shows the lifecycle of a request that failed after a success status', () => {
    expect(requestStatusText(200, { successful: false, state: 'failed' })).toEqual({
      text: 'Failed',
      code: false,
      hiddenStatus: 200,
    })
    expect(requestStatusText(200, { successful: false, state: 'aborted' })).toMatchObject({
      text: 'Aborted',
      hiddenStatus: 200,
    })
  })

  it('shows the lifecycle of a request without a status', () => {
    expect(requestStatusText(undefined, { successful: false, state: 'client_closed' })).toEqual({
      text: 'Client closed',
      code: false,
      hiddenStatus: undefined,
    })
  })
})

describe('formatLatency', () => {
  it('carries rounded seconds into the next minute', () => {
    expect(formatLatency(119_499)).toBe('1m 59s')
    expect(formatLatency(119_500)).toBe('2m 0s')
    expect(formatLatency(119_900)).toBe('2m 0s')
    expect(formatLatency(3_599_900)).toBe('60m 0s')
  })

  it('preserves the existing units and precision', () => {
    expect(formatLatency(undefined)).toBe('-')
    expect(formatLatency(Number.NaN)).toBe('-')
    expect(formatLatency(Number.POSITIVE_INFINITY)).toBe('-')
    expect(formatLatency(-1)).toBe('-')
    expect(formatLatency(142)).toBe('142ms')
    expect(formatLatency(1_720)).toBe('1.72s')
    expect(formatLatency(10_123)).toBe('10.1s')
    expect(formatLatency(60_000)).toBe('1m 0s')
    expect(formatLatency(184_000)).toBe('3m 4s')
  })
})
