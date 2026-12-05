import { describe, expect, it } from 'vitest'
import {
  externalDecisionHealth,
  formatLatency,
  formatRate,
  isDecisionObservations,
} from './useDecisionObservations'

const observed = {
  records: 10,
  requests: 8,
  failed: 2,
  timed_out: 1,
  models: [],
  questions: [],
  answers: [],
  latency: [],
  latency_unavailable: 'no Router metrics URL is configured (TARGET_ROUTER_METRICS_URL)',
}

describe('decision observations', () => {
  it('accepts only a well-formed summary', () => {
    expect(isDecisionObservations(observed)).toBe(true)
    expect(isDecisionObservations({ ...observed, answers: undefined })).toBe(false)
    expect(isDecisionObservations(null)).toBe(false)
  })

  it('reads an external API health and says why latency is missing', () => {
    expect(externalDecisionHealth(observed, 'remote-decider')).toEqual({
      requests: 8,
      answered: 6,
      timedOut: 1,
      successRate: 0.75,
      p50: undefined,
      p95: undefined,
      latencyNote: 'no Router metrics URL is configured (TARGET_ROUTER_METRICS_URL)',
    })
    expect(externalDecisionHealth(null, 'remote-decider')).toBeNull()
    expect(
      externalDecisionHealth({ ...observed, requests: 0, failed: 0 }, 'remote-decider')
        ?.successRate,
    ).toBeNull()
  })

  it('formats rates and latencies', () => {
    expect(formatRate(0.975)).toBe('97.5%')
    expect(formatRate(1)).toBe('100%')
    expect(formatRate(null)).toBe('—')
    expect(formatLatency(240.4)).toBe('240 ms')
    expect(formatLatency(1530)).toBe('1.53 s')
    expect(formatLatency(undefined)).toBe('—')
  })
})
