import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { DEFAULT_LIMITS, makeManifest } from './model'
import RunResults from './RunResults'
import type { Report, Run, TargetMetrics } from './types'

function renderResults(
  target: TargetMetrics & Run['progress'],
  benchmarks: Report['benchmarks'],
): string {
  const { total, completed, failed } = target
  const run: Run = {
    id: 'rubric-run',
    status: failed ? 'failed' : 'completed',
    created_at: '',
    updated_at: '',
    progress: { total, completed, failed },
    manifest: makeManifest('Rubric', 'live', 'smoke', undefined, [], DEFAULT_LIMITS),
  }
  const report: Report = {
    version: 'sr-bench-1.0',
    run_id: run.id,
    status: run.status,
    summary: { targets: [target] },
    benchmarks,
    provenance: {},
    limitations: [],
  }
  return renderToStaticMarkup(
    <RunResults
      run={run}
      report={report}
      reportRead={{ loading: false, error: '' }}
      visible={false}
    />,
  )
    .replace(/<[^>]+>/g, ' ')
    .replace(/\s+/g, ' ')
}

const binary = {
  id: 'model',
  total: 2,
  completed: 2,
  scored: 2,
  failed: 0,
  pending: 0,
  correct: 1,
  accuracy: 0.5,
  macro_accuracy: 0.5,
}

function rubric(score: number | null) {
  const completed = score === null ? 1 : 2
  return {
    ...binary,
    result_kind: 'weighted-rubric-v1',
    completed,
    scored: completed,
    failed: 2 - completed,
    correct: null,
    accuracy: null,
    macro_accuracy: null,
    weighted_rubric: { complete: completed === 2, mean_normalized: score },
  }
}

const benchmark = 'draco-routed-answer-v1'

function credit(score: number | null) {
  const completed = score === null ? 1 : 2
  return {
    ...binary,
    result_kind: 'token-coverage-v1',
    completed,
    scored: completed,
    failed: 2 - completed,
    correct: null,
    accuracy: null,
    macro_accuracy: null,
    token_coverage: { complete: completed === 2, mean_credit: score },
  }
}

const agentTask = 'agent-task-chat-v1'

describe('run result scores', () => {
  it.each([0.75, 0])('shows a completed weighted score of %s by target and benchmark', (score) => {
    const row = rubric(score)
    const text = renderResults(row, [{ ...row, benchmark }])
    const [target, matrix] = text.split('Scores by benchmark')
    for (const section of [target, matrix]) {
      expect(section).toContain(`Weighted rubric score: ${score * 100}%`)
      expect(section).toContain('Binary accuracy unavailable')
      expect(section).not.toContain('Incomplete')
    }
  })

  it('does not turn a missing grade into an earned zero', () => {
    const row = rubric(null)
    const text = renderResults(row, [{ ...row, benchmark }])
    expect(text).toContain('Incomplete')
    expect(text).toContain('Binary accuracy unavailable')
    expect(text).not.toContain('Weighted rubric score:')
  })

  it.each([0.625, 0])('shows completed task credit of %s by target and benchmark', (score) => {
    const row = credit(score)
    const text = renderResults(row, [{ ...row, benchmark: agentTask }])
    const [target, matrix] = text.split('Scores by benchmark')
    for (const section of [target, matrix]) {
      expect(section).toContain(`Mean task credit: ${score * 100}%`)
      expect(section).toContain('Binary accuracy unavailable')
      expect(section).not.toContain('Incomplete')
    }
    expect(target).not.toContain('— / 2')
    expect(text).toContain('Task credit requires every planned grade')
  })

  it('does not turn missing task credit into zero', () => {
    const row = credit(null)
    const text = renderResults(row, [{ ...row, benchmark: agentTask }])
    expect(text).toContain('Incomplete')
    expect(text).toContain('Binary accuracy unavailable')
    expect(text).not.toContain('Mean task credit:')
  })

  it('does not combine binary and weighted scores', () => {
    const mixed = {
      ...binary,
      total: 4,
      completed: 4,
      scored: 4,
      result_kind: 'mixed',
      correct: null,
      accuracy: null,
      macro_accuracy: null,
    }
    const text = renderResults(mixed, [
      { ...rubric(0.75), benchmark },
      { ...binary, benchmark: 'mmlu-pro' },
    ])
    const [target, matrix] = text.split('Scores by benchmark')
    expect(target).toContain('Binary accuracy unavailable')
    expect(target).not.toContain('75%')
    expect(matrix).toContain('Weighted rubric score: 75%')
    expect(matrix).toContain('50%')
  })

  it.each([0, 1])(
    'marks mixed target quality as not applicable with %i completed observations',
    (observed) => {
      const cache = {
        ...binary,
        result_kind: 'cache-observation-v1',
        total: 1,
        completed: observed,
        failed: 1 - observed,
        scored: 0,
        observed,
        correct: null,
        accuracy: null,
        macro_accuracy: null,
      }
      const mixed = { ...cache, result_kind: 'mixed', total: 3, completed: 2 + observed, scored: 2 }
      const [target, matrix] = renderResults(mixed, [
        { ...binary, benchmark: 'mmlu-pro' },
        { ...cache, benchmark: 'cache-token-probe-v1' },
      ]).split('Accuracy by benchmark')
      expect(target).toContain('Not applicable')
      expect(target).not.toContain('Binary accuracy unavailable')
      expect(matrix).toContain('50%')
    },
  )

  it('still shows accuracy and the correct count for a binary cohort', () => {
    const text = renderResults(binary, [{ ...binary, benchmark: 'mmlu-pro' }])
    const [target, matrix] = text.split('Accuracy by benchmark')
    expect(target).toContain('Macro accuracy')
    expect(target).toContain('1 / 2')
    expect(target).toContain('50%')
    expect(matrix).toContain('50%')
    expect(text).not.toContain('Binary accuracy unavailable')
  })
})
