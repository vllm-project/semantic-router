import { useEffect, useState } from 'react'
import { workloadAnalysisApi, type WorkloadIteration } from './workloadAnalysisApi'
import WorkloadMetricTable from './WorkloadMetricTable'
import { dollars, duration, points } from './workloadMetricFormat'
import type { WorkloadRun } from './workloadApi'
import css from './WorkloadWorkspace.module.css'

export default function WorkloadIterations({
  project,
  runs,
  openRun,
}: {
  project: string
  runs: WorkloadRun[]
  openRun: (id: string) => void
}) {
  const [previous, setPrevious] = useState('')
  const [current, setCurrent] = useState('')
  const [selection, setSelection] = useState<{ previous: string; current: string }>()
  const [result, setResult] = useState<WorkloadIteration>()
  const [error, setError] = useState('')
  const available = runs.filter(
    (run) =>
      run.total > 0 && run.finished === run.total && !['queued', 'running'].includes(run.status),
  )

  useEffect(() => {
    if (!selection) return
    const controller = new AbortController()
    workloadAnalysisApi
      .iterations(project, selection.previous, selection.current, controller.signal)
      .then((value) => {
        if (!controller.signal.aborted) setResult(value)
      })
      .catch((cause) => {
        if (!controller.signal.aborted) setError(String(cause))
      })
    return () => controller.abort()
  }, [project, selection])

  const before = result?.previous.summary.router
  const after = result?.current.summary.router
  const costDelta =
    result &&
    !result.price_changed &&
    before?.cost_per_request_usd != null &&
    after?.cost_per_request_usd != null
      ? after.cost_per_request_usd - before.cost_per_request_usd
      : null
  const latencyDelta =
    result &&
    before?.latency_n === result.total_pairs &&
    after?.latency_n === result.total_pairs &&
    before.p95_s != null &&
    after.p95_s != null
      ? after.p95_s - before.p95_s
      : null

  return (
    <section className={css.trace} aria-label="Compare router configs">
      <h3>Compare router configs</h3>
      <p>Choose two runs on the same saved workload and evaluation settings.</p>
      {available.length < 2 ? (
        <p>Finish a second run to compare configs.</p>
      ) : (
        <>
          <div className={css.form}>
            <label className={css.field}>
              Previous run
              <select
                aria-label="Previous run"
                value={previous}
                onChange={(event) => {
                  setPrevious(event.target.value)
                  setSelection(undefined)
                  setResult(undefined)
                  setError('')
                }}
              >
                <option value="">Choose previous run</option>
                {available.map((run) => (
                  <option key={run.id} value={run.id}>
                    {run.name} · {run.id.slice(-6)}
                  </option>
                ))}
              </select>
            </label>
            <label className={css.field}>
              Current run
              <select
                aria-label="Current run"
                value={current}
                onChange={(event) => {
                  setCurrent(event.target.value)
                  setSelection(undefined)
                  setResult(undefined)
                  setError('')
                }}
              >
                <option value="">Choose current run</option>
                {available.map((run) => (
                  <option key={run.id} value={run.id}>
                    {run.name} · {run.id.slice(-6)}
                  </option>
                ))}
              </select>
            </label>
            <button
              disabled={!previous || !current || previous === current}
              onClick={() => {
                setResult(undefined)
                setError('')
                setSelection({ previous, current })
              }}
            >
              Compare runs
            </button>
          </div>
          {error && <p role="alert">{error}</p>}
          {selection && !result && !error && <p role="status">Comparing saved runs…</p>}
          {result && before && after && (
            <>
              <p>
                Previous config{' '}
                <code className={css.digest}>
                  {result.previous.plan.targets.router.config_hash}
                </code>
              </p>
              <p>
                Current config{' '}
                <code className={css.digest}>{result.current.plan.targets.router.config_hash}</code>
              </p>
              <WorkloadMetricTable
                left={before}
                right={after}
                leftLabel="Previous router"
                rightLabel="Current router"
                total={result.total_pairs}
              />
              <p>
                Change in quality gap versus fixed model {points(result.quality_delta)} ·{' '}
                {result.matched_scored_pairs}/{result.total_pairs} scored in both runs
                {result.quality_delta_ci95 && (
                  <>
                    {' '}
                    · 95% interval {points(result.quality_delta_ci95[0])} to{' '}
                    {points(result.quality_delta_ci95[1])}
                  </>
                )}
              </p>
              <p>
                Change in cost per request{' '}
                {costDelta === null ? (
                  'Unavailable'
                ) : (
                  <>
                    {costDelta < 0 ? '−' : '+'}
                    {dollars(Math.abs(costDelta))}
                  </>
                )}{' '}
                · Change in router p95{' '}
                {latencyDelta === null ? (
                  'Unavailable'
                ) : (
                  <>
                    {latencyDelta < 0 ? '−' : '+'}
                    {duration(Math.abs(latencyDelta))}
                  </>
                )}
              </p>
              {result.previous.plan.scorer === 'exact_match' && (
                <>
                  <h4>Router matches lost</h4>
                  {result.router_match_losses.length > 0 ? (
                    <ul className={css.uploadRows}>
                      {result.router_match_losses.map((eventId) => (
                        <li key={eventId}>{eventId}</li>
                      ))}
                    </ul>
                  ) : (
                    <p>No router matches lost in scored pairs.</p>
                  )}
                </>
              )}
              <h4>Quality gap regressions</h4>
              {result.quality_regressions.length > 0 ? (
                <ul className={css.uploadRows}>
                  {result.quality_regressions.map((row) => (
                    <li key={row.event_id}>
                      {row.event_id} · {points(row.quality_delta)}
                    </li>
                  ))}
                </ul>
              ) : (
                <p>No quality gap regressions observed in scored pairs.</p>
              )}
              {result.notes.map((note) => (
                <p key={note}>{note}</p>
              ))}
              <button onClick={() => openRun(result.current.id)}>Open current run</button>
            </>
          )}
        </>
      )}
    </section>
  )
}
