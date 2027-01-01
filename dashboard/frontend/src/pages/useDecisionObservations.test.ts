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
  models: [
    { model: 'synthetic-decider', calls: 9, requests: 8, failed: 2, timed_out: 1 },
    { model: 'other-decider', calls: 3, requests: 3, failed: 0, timed_out: 0 },
  ],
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

  it('reads an external API health from its own calls and says why latency is missing', () => {
    expect(externalDecisionHealth(observed, 'remote-decider', 'synthetic-decider')).toEqual({
      requests: 8,
      answered: 6,
      timedOut: 1,
      successRate: 0.75,
      p50: undefined,
      p95: undefined,
      latencyNote: 'no Router metrics URL is configured (TARGET_ROUTER_METRICS_URL)',
    })
    expect(externalDecisionHealth(null, 'remote-decider')).toBeNull()
    // Another deployment's successful calls do not make an idle one look healthy.
    expect(externalDecisionHealth(observed, 'idle-decider', 'idle-model')).toMatchObject({
      requests: 0,
      successRate: null,
    })
    expect(
      externalDecisionHealth({ ...observed, models: [] }, 'remote-decider', 'synthetic-decider')
        ?.successRate,
    ).toBeNull()
  })

  it('counts the calls Replay records under the deployment name too', () => {
    const byDeployment = {
      ...observed,
      models: [
        { model: 'remote-decider', calls: 5, requests: 4, failed: 1, timed_out: 0 },
        { model: 'synthetic-decider', calls: 2, requests: 2, failed: 0, timed_out: 1 },
        { model: 'other-decider', calls: 3, requests: 3, failed: 0, timed_out: 0 },
      ],
    }
    expect(
      externalDecisionHealth(byDeployment, 'remote-decider', 'synthetic-decider'),
    ).toMatchObject({
      requests: 6,
      answered: 5,
      timedOut: 1,
    })
    expect(externalDecisionHealth(byDeployment, 'remote-decider')).toMatchObject({
      requests: 4,
      answered: 3,
    })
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
