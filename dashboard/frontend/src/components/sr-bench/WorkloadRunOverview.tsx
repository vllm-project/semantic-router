import { useEffect, useState } from 'react'
import { workloadAnalysisApi, type WorkloadOverview } from './workloadAnalysisApi'
import WorkloadMetricTable from './WorkloadMetricTable'
import { dollars, duration, percent, points } from './workloadMetricFormat'
import WorkloadHumanReview from './WorkloadHumanReview'
import css from './WorkloadWorkspace.module.css'

const verdictText = {
  pass: 'Meets adoption criteria',
  fail: 'Does not meet adoption criteria',
  insufficient_evidence: 'Insufficient evidence',
}
const gateText = (value: boolean | null) =>
  value === null ? 'Inconclusive' : value ? 'Met' : 'Missed'

export default function WorkloadRunOverview({
  project,
  run,
  canWrite,
  inspect,
}: {
  project: string
  run: string
  canWrite: boolean
  inspect: (offset: number, eventId: string) => void
}) {
  const [report, setReport] = useState<WorkloadOverview>()
  const [error, setError] = useState('')
  const [revision, setRevision] = useState(0)
  const [regression, setRegression] = useState('')

  useEffect(() => {
    const controller = new AbortController()
    workloadAnalysisApi
      .overview(project, run, controller.signal)
      .then((result) => {
        if (!controller.signal.aborted) {
          setReport(result)
          setError('')
        }
      })
      .catch((cause) => {
        if (!controller.signal.aborted) setError(String(cause))
      })
    return () => controller.abort()
  }, [project, run, revision])

  async function download() {
    if (!report) return
    try {
      const detailed = await workloadAnalysisApi.report(project, run, new AbortController().signal)
      const url = URL.createObjectURL(
        new Blob([JSON.stringify(detailed, null, 2)], { type: 'application/json' }),
      )
      const link = document.createElement('a')
      link.href = url
      link.download = `workload-report-${run}.json`
      link.click()
      setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (cause) {
      setError(String(cause))
    }
  }

  if (!report) return <p role={error ? 'alert' : 'status'}>{error || 'Loading run report…'}</p>
  const { summary, criteria, gates } = report
  const interval = summary.quality.delta_ci95
  const item = report.regressions.find((row) => row.event_id === regression)
  return (
    <section className={css.trace} aria-label="Run report">
      <div className={css.form}>
        <h3>Run report</h3>
        <button onClick={() => void download()}>Download report JSON</button>
      </div>
      {error && <p role="alert">{error}</p>}
      <p>
        <strong>{verdictText[report.verdict]}</strong> · Router config{' '}
        <code className={css.digest}>{report.plan.targets.router.config_hash}</code>
      </p>
      <WorkloadMetricTable
        left={summary.baseline}
        right={summary.router}
        leftLabel="Fixed model"
        rightLabel="Router"
        total={summary.cases}
      />
      <p>
        Router cost savings {percent(summary.savings_fraction)} · {summary.quality.scored_pairs}/
        {summary.cases} scored pairs · {summary.quality.independent_groups} independent groups
      </p>
      {summary.quality.delta !== null && (
        <p>
          {report.plan.scorer === 'pairwise_judge'
            ? 'Net judge preference for router'
            : 'Paired quality change'}{' '}
          {points(summary.quality.delta)}
          {interval && (
            <>
              {' '}
              · 95% interval {points(interval[0])} to {points(interval[1])}
            </>
          )}
        </p>
      )}
      {report.plan.scorer === 'pairwise_judge' && (
        <p>
          Judge preference · Router {summary.quality.wins_ties_losses.router ?? 0} · Fixed{' '}
          {summary.quality.wins_ties_losses.baseline ?? 0} · Ties{' '}
          {summary.quality.wins_ties_losses.tie ?? 0}
        </p>
      )}
      <p>
        Known evaluation spend {dollars(report.spend.known_cost_usd)} · Judge spend{' '}
        {dollars(report.spend.judge_cost_usd)} · {report.spend.unknown_calls} calls with unknown
        cost
      </p>
      <details>
        <summary>Adoption criteria and evidence</summary>
        <ul>
          <li>
            Quality loss at most {points(-criteria.quality_margin).replace('-', '')} with at least{' '}
            {criteria.min_cases} scored pairs · {gateText(gates.quality)}
          </li>
          <li>
            Cost savings at least {percent(criteria.min_savings)} · {gateText(gates.cost)}
          </li>
          <li>
            Router p95 at most {duration(criteria.max_p95_s)} · {gateText(gates.latency)}
          </li>
          {gates.critical_slices.map((slice) => (
            <li key={slice.label}>
              {slice.label} quality · {gateText(slice.met)}
            </li>
          ))}
        </ul>
        {report.limitations.length > 0 && (
          <ul>
            {report.limitations.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        )}
        <p>{report.method}</p>
      </details>
      <h4>Regressed cases</h4>
      {report.regressions.length ? (
        <>
          <p>
            {report.regressions.length} observed differences where the router scored lower, failed,
            cost more, or ran slower. Single measurements can vary.
          </p>
          <div className={css.form}>
            <label className={css.field}>
              Regressed case
              <select
                aria-label="Regressed case"
                value={regression}
                onChange={(event) => setRegression(event.target.value)}
              >
                <option value="">Choose a case</option>
                {report.regressions.map((row) => (
                  <option key={row.event_id} value={row.event_id}>
                    {row.event_id} · {row.reasons.join(', ')}
                  </option>
                ))}
              </select>
            </label>
            <button
              disabled={!item}
              onClick={() => {
                if (item) inspect(item.offset, item.event_id)
              }}
            >
              Inspect paired answers
            </button>
          </div>
        </>
      ) : (
        <p>No regressions observed in available paired measurements.</p>
      )}
      <h4>Workload slices</h4>
      {report.slices.length ? (
        <div className={css.metricScroll}>
          <table className={css.metricTable}>
            <thead>
              <tr>
                <th scope="col">Tag</th>
                <th scope="col">Scored / total</th>
                <th scope="col">Quality change</th>
                <th scope="col">Cost savings</th>
                <th scope="col">Router p95</th>
              </tr>
            </thead>
            <tbody>
              {report.slices.map((slice) => (
                <tr key={slice.label}>
                  <th scope="row">
                    {slice.label}
                    {slice.critical ? ' · Critical' : ''}
                    {slice.quality_regression ? ' · Quality regression' : ''}
                  </th>
                  <td>
                    {slice.summary.quality.scored_pairs}/{slice.summary.cases}
                  </td>
                  <td>
                    {points(slice.summary.quality.delta)}
                    {slice.summary.quality.delta_ci95 && (
                      <>
                        {' '}
                        ({points(slice.summary.quality.delta_ci95[0])} to{' '}
                        {points(slice.summary.quality.delta_ci95[1])})
                      </>
                    )}
                  </td>
                  <td>{percent(slice.summary.savings_fraction)}</td>
                  <td>{duration(slice.summary.router.p95_s)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p>Tag captured requests to see workload slices.</p>
      )}
      {report.additional_slices > 0 && (
        <p>{report.additional_slices} additional tag values outside the 50 displayed slices.</p>
      )}
      {report.human_review && (
        <WorkloadHumanReview
          project={project}
          run={run}
          review={report.human_review}
          canWrite={canWrite}
          onSave={() => setRevision((current) => current + 1)}
        />
      )}
    </section>
  )
}
