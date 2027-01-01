import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

import { HomeTrafficChart } from './HomeTrafficChart'
import type { HomeAggregate, TrafficView } from './homeSupport'
import type { HomeTraffic } from './homeTraffic'

const view: TrafficView = {
  points: [
    {
      start: Date.parse('2026-11-18T11:00:00Z'),
      requests: 3,
      cached: 0,
      failed: 0,
      cost: 0,
    },
  ],
  intervalMs: 3_600_000,
  coversRange: true,
  sampled: 3,
  latency: { p50: 200, p95: 300 },
  hasBaseline: false,
}

const aggregate = {
  record_count: 4,
  lifecycle: { completed: 4, failed: 0, aborted: 0, in_progress: 0, unknown: 0 },
  summary: {
    total_saved: 0,
    baseline_spend: 0,
    actual_spend: 0,
    cost_record_count: 0,
    excluded_record_count: 0,
  },
  model_selection: [],
  decision_distribution: [],
} satisfies HomeAggregate

function traffic(windowError: string | null): HomeTraffic {
  return {
    aggregate,
    rows: [],
    harnessCounts: null,
    window: view,
    titles: {},
    aggregateLoading: false,
    rowsLoading: false,
    error: null,
    rowsError: null,
    windowError,
    refresh: vi.fn(),
  }
}

describe('HomeTrafficChart', () => {
  it('keeps the last chart and exposes a fallback refresh failure', () => {
    const html = renderToStaticMarkup(
      <MemoryRouter>
        <HomeTrafficChart
          traffic={traffic('The newest requests could not be refreshed')}
          view={view}
          range="24h"
        />
      </MemoryRouter>,
    )

    expect(html).toContain('Traffic refresh failed')
    expect(html).toContain('Showing the last loaded traffic')
    expect(html).toContain('The newest requests could not be refreshed')
    expect(html).toContain('Try again')
  })

  it('does not report an old fallback error after an aggregate series takes over', () => {
    const withSeries = {
      ...aggregate,
      traffic: {
        since: '2026-11-17T12:00:00Z',
        interval_seconds: 3600,
        buckets: [{ start: '2026-11-18T11:00:00Z', requests: 4, cached: 0, failed: 0, cost: [] }],
      },
    } as HomeAggregate
    const html = renderToStaticMarkup(
      <MemoryRouter>
        <HomeTrafficChart
          traffic={{ ...traffic('obsolete fallback error'), aggregate: withSeries }}
          view={view}
          range="24h"
        />
      </MemoryRouter>,
    )

    expect(html).not.toContain('Traffic refresh failed')
    expect(html).not.toContain('obsolete fallback error')
  })
})
