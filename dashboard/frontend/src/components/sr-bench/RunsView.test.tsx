import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { TooltipProvider } from '../../ui'
import RunsView from './RunsView'
import { parseRunFilters } from './runPresentation'
import type { Run, TargetMetrics } from './types'

function makeRun(id: string, name: string, targets: TargetMetrics[]): Run {
  return {
    id,
    status: 'completed',
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:01:00Z',
    manifest: {
      version: 'sr-bench-1.0',
      name,
      mode: 'live',
      profile: 'quick',
      seed: 7,
      targets: targets.map((target) => ({
        id: target.id,
        kind: 'single',
        base_url: 'https://example.com/v1',
        model: `${target.id}-model`,
      })),
      cases: [{ id: 'case-0' }],
      sampling: { temperature: 1, max_tokens: 100 },
      limits: {
        concurrency: 1,
        total_timeout_s: 30,
        idle_timeout_s: 10,
        max_output_tokens: 100,
        max_output_chars: 1000,
        repetition_window: 100,
        repetition_limit: 5,
        max_cost_usd: 1,
        max_run_seconds: 100,
        max_calls_per_case: 1,
      },
    },
    progress: { total: 14, completed: 14, failed: 0 },
    summary: { targets },
  }
}

const baseTarget = (id: string, overrides: Partial<TargetMetrics> = {}): TargetMetrics => ({
  id,
  total: 14,
  completed: 14,
  scored: 14,
  failed: 0,
  pending: 0,
  macro_accuracy: 0.5,
  accuracy: 0.5,
  ...overrides,
})

function renderRunsView(runs: Run[]): string {
  return renderToStaticMarkup(
    <TooltipProvider>
      <RunsView
        runs={runs}
        loaded
        catalog={null}
        filters={parseRunFilters(new URLSearchParams())}
        onFilters={() => {}}
        onExperiment={() => {}}
        actorID="actor-1"
        canWrite={false}
        canRun={false}
        onOpenRun={() => {}}
        onCompare={() => {}}
        onRerun={() => {}}
        onNewEvaluation={() => {}}
        onCandidate={() => {}}
        onChanged={() => {}}
      />
    </TooltipProvider>,
  )
}

function bodyRowFor(html: string, runID: string): string {
  const rows = html.match(/<tr\b[^>]*>[\s\S]*?<\/tr>/g) ?? []
  const match = rows.find((row) => row.includes(runID))
  expect(match).toBeDefined()
  return match!
}

describe('RunsView Cost column', () => {
  it('hides the Cost column when every run has an explicitly unknown total spend', () => {
    const unknownOnly = makeRun('run-unknown-1', 'Unknown judge cost', [
      baseTarget('one', {
        cost_usd: 1,
        evaluation_cost_usd: null,
        total_spend_usd: null,
      }),
    ])
    const html = renderRunsView([unknownOnly])
    const headers = html.match(/<th\b[^>]*>[\s\S]*?<\/th>/g) ?? []
    expect(headers.some((cell) => cell.includes('Cost'))).toBe(false)
    expect(html).not.toContain('$1.00')
  })

  it('keeps the Cost column for a mixed list and renders an unavailable value for the unknown-total row', () => {
    const unknownRun = makeRun('run-unknown', 'Unknown judge cost', [
      baseTarget('one', {
        cost_usd: 1,
        evaluation_cost_usd: null,
        total_spend_usd: null,
      }),
    ])
    const pricedRun = makeRun('run-priced', 'Priced run', [
      baseTarget('two', {
        cost_usd: 2,
        evaluation_cost_usd: 0.5,
        total_spend_usd: 2.5,
      }),
    ])
    const legacyRun = makeRun('run-legacy', 'Legacy summary', [
      baseTarget('three', {
        cost_usd: 0.75,
      }),
    ])

    const html = renderRunsView([unknownRun, pricedRun, legacyRun])
    const headers = html.match(/<th\b[^>]*>[\s\S]*?<\/th>/g) ?? []
    const costColumnIndex = headers.findIndex((cell) => cell.includes('Cost'))
    expect(costColumnIndex).toBeGreaterThan(-1)

    const cellText = (rowHtml: string, columnIndex: number) => {
      const cells = rowHtml.match(/<td\b[^>]*>[\s\S]*?<\/td>/g) ?? []
      return (cells[columnIndex] ?? '').replace(/<[^>]+>/g, '').trim()
    }

    expect(cellText(bodyRowFor(html, 'run-unknown'), costColumnIndex)).toBe('—')
    expect(bodyRowFor(html, 'run-unknown')).not.toContain('$1.00')
    expect(cellText(bodyRowFor(html, 'run-priced'), costColumnIndex)).toBe('$2.50')
    expect(cellText(bodyRowFor(html, 'run-legacy'), costColumnIndex)).toBe('$0.75')
  })
})
