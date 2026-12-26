import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import RunResults from './RunResults'
import { DEFAULT_LIMITS, hasScoredOutcomes } from './model'
import type { Report, Run, TargetMetrics } from './types'

const observation: TargetMetrics = {
  id: 'subject',
  result_kind: 'cache-observation-v1',
  total: 1,
  completed: 1,
  failed: 0,
  pending: 0,
  scored: 0,
  observed: 1,
  complete: true,
  correct: null,
  accuracy: null,
  accuracy_ci95: null,
  macro_accuracy: null,
  sr_bench_score: null,
}

function renderMetrics(metrics: TargetMetrics, status: Run['status'] = 'completed'): string {
  const run: Run = {
    id: 'observation-run',
    status,
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:01:00Z',
    progress: {
      total: metrics.total ?? 0,
      completed: metrics.completed ?? 0,
      failed: metrics.failed ?? 0,
    },
    manifest: {
      version: 'sr-bench-1.0',
      name: 'Cache observation',
      mode: 'live',
      profile: 'quick',
      seed: 0,
      targets: [
        {
          id: 'subject',
          kind: 'single',
          model: 'requested-model',
          base_url: 'http://127.0.0.1:8000/v1',
        },
      ],
      limits: DEFAULT_LIMITS,
      sampling: { temperature: 0, max_tokens: 16 },
    },
  }
  const report: Report = {
    version: 'sr-bench-1.0',
    run_id: run.id,
    status,
    summary: { targets: [metrics] },
    benchmarks: [{ ...metrics, benchmark: 'cache-token-probe-v1' }],
    limitations: [],
    provenance: {},
  }
  return renderToStaticMarkup(
    <RunResults run={run} report={report} reportRead={{ loading: false, error: '' }} visible />,
  )
}

describe('observation-only quality presentation', () => {
  it.each([
    observation,
    { ...observation, result_kind: 'mixed', total: 2, completed: 2, scored: 1 },
  ])('does not label a completed $result_kind report as incomplete quality', (metrics) => {
    expect(hasScoredOutcomes(metrics)).toBe(false)
    const html = renderMetrics(metrics)
    expect(html).toContain('>Not applicable<')
    expect(html).not.toContain('>Incomplete<')
    expect(html).not.toContain('95% CI')
    expect(html).not.toContain('failures count as incorrect')
    expect(metrics.scored).toBe(metrics.result_kind === 'mixed' ? 1 : 0)
  })

  it('keeps quality inapplicable when the observation sequence itself fails', () => {
    const html = renderMetrics(
      { ...observation, completed: 0, observed: 0, failed: 1, complete: false },
      'failed',
    )
    expect(html).toContain('>Not applicable<')
    expect(html).not.toContain('>Incomplete<')
    expect(html).not.toContain('>Pending<')
    expect(html).toContain('<td>1</td>')
  })

  it.each(['weighted-rubric-v1', 'token-coverage-v1'])(
    'does not present a fully scored %s result as incomplete binary accuracy',
    (result_kind) => {
      const metrics = { ...observation, result_kind, scored: 1, observed: undefined }
      expect(hasScoredOutcomes(metrics)).toBe(true)
      const html = renderMetrics(metrics)
      expect(html).toContain('>Not applicable<')
      expect(html).not.toContain('>Incomplete<')
      expect(html).not.toContain('failures count as incorrect')
    },
  )

  it.each([undefined, 'binary'])(
    'keeps incomplete and pending accuracy for %s binary runs',
    (result_kind) => {
      const binary = {
        ...observation,
        result_kind,
        observed: undefined,
        correct: 0,
        complete: false,
      }
      expect(renderMetrics(binary)).toContain('>Incomplete<')
      expect(renderMetrics(binary, 'running')).toContain('>Pending<')
      expect(renderMetrics(binary)).not.toContain('>Not applicable<')
    },
  )
})
