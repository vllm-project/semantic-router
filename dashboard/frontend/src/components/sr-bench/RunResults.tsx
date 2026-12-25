import type { ReactNode } from 'react'
import { Button, cn } from '../../ui'
import { QualityCostChart, RoutingBars } from './EvaluationCharts'
import {
  active,
  binaryAccuracyApplies,
  hasScoredOutcomes,
  money,
  number,
  percent,
  reportDistribution,
  seconds,
  tokenTotal,
} from './model'
import type { Manifest, Report, Run, TargetMetrics } from './types'
import { targetName } from './targetPresentation'
import { benchmarkTitle } from './datasetPresentation'
import AccountingCorrection from './AccountingCorrection'
import OutputDiagnostics from './OutputDiagnostics'
import DatasetExposure from './DatasetExposure'
import { BenchLoading, Disclosure, Notice, TableFrame } from './benchUi'
import { benchTable, benchText } from './benchStyles'

const observationOnly = (target: TargetMetrics) =>
  target.result_kind === 'cache-observation-v1' || target.result_kind === 'session-observation-v1'

const hasMixedObservations = (
  target: TargetMetrics,
): target is TargetMetrics & { observed: number } =>
  target.result_kind === 'mixed' && typeof target.observed === 'number'

function outcomeHeading(targets: TargetMetrics[]): string {
  if (targets.some(hasMixedObservations)) return 'Scored + observed'
  if (targets.length && targets.every(observationOnly)) return 'Observed'
  return targets.some(observationOnly) ? 'Scored or observed' : 'Scored'
}

function outcomeCounts(target: TargetMetrics): string {
  const planned = number(target.total)
  if (hasMixedObservations(target)) {
    const count = target.scored === undefined ? undefined : target.scored + target.observed
    return `${number(count)} / ${planned} (${number(target.scored)} scored, ${number(target.observed)} observed)`
  }
  return `${number(observationOnly(target) ? target.observed : target.scored)} / ${planned}`
}

interface GradedQuality {
  label: string
  score: number | null
}

function completedMean(complete: boolean, mean: number | null): number | null {
  return complete && typeof mean === 'number' && Number.isFinite(mean) ? mean : null
}

/** Weighted rubric and token-coverage cohorts have a labeled mean only when fully graded. */
function gradedQuality(target: TargetMetrics): GradedQuality | null {
  const rubric = target.weighted_rubric
  if (rubric) {
    return {
      label: 'Weighted rubric score',
      score: completedMean(rubric.complete, rubric.mean_normalized),
    }
  }
  const coverage = target.token_coverage
  if (coverage) {
    return {
      label: 'Mean task credit',
      score: completedMean(coverage.complete, coverage.mean_credit),
    }
  }
  return null
}

function benchmarkScore(row: TargetMetrics | undefined): number | null {
  if (!row) return null
  const quality = gradedQuality(row)
  if (quality) return quality.score
  return binaryAccuracyApplies(row) && hasScoredOutcomes(row) && typeof row.accuracy === 'number'
    ? row.accuracy
    : null
}

function QualityScore({ target, running }: { target: TargetMetrics; running: boolean }) {
  const quality = gradedQuality(target)
  return (
    <>
      {quality && quality.score !== null
        ? `${quality.label}: ${percent(quality.score)}`
        : running
          ? 'Pending'
          : 'Incomplete'}
      <small className="block text-muted-foreground">Binary accuracy unavailable</small>
    </>
  )
}

export function MetricsTable({
  targets,
  manifest,
  preview,
  running,
  summary = false,
}: {
  targets: TargetMetrics[]
  manifest: Manifest
  preview: boolean
  running: boolean
  summary?: boolean
}) {
  return (
    <TableFrame>
      <table className={benchTable}>
        <thead>
          <tr>
            <th>Target</th>
            <th>
              {targets.some((target) => !binaryAccuracyApplies(target))
                ? 'Quality'
                : summary
                  ? 'Macro accuracy'
                  : 'Accuracy'}
            </th>
            <th>Correct / denominator</th>
            <th>{outcomeHeading(targets)} / planned</th>
            <th>Failures</th>
            <th>Observed model cost</th>
            <th>Tokens</th>
            <th>Latency p50 / p95</th>
          </tr>
        </thead>
        <tbody>
          {targets.map((target) => (
            <tr key={target.id}>
              <th scope="row">{targetName(manifest, target.id)}</th>
              <td>
                {preview ? (
                  'Preview only'
                ) : gradedQuality(target) ? (
                  <QualityScore target={target} running={running} />
                ) : !binaryAccuracyApplies(target) ? (
                  target.result_kind === 'mixed' && target.observed === undefined ? (
                    'Binary accuracy unavailable'
                  ) : (
                    'Not applicable'
                  )
                ) : hasScoredOutcomes(target) ? (
                  percent(summary ? target.macro_accuracy : target.accuracy)
                ) : running ? (
                  'Pending'
                ) : (
                  'Incomplete'
                )}
                {!preview &&
                  !summary &&
                  binaryAccuracyApplies(target) &&
                  hasScoredOutcomes(target) &&
                  Array.isArray(target.accuracy_ci95) && (
                    <small>
                      95% CI {target.accuracy_ci95.map((value) => percent(value)).join(' – ')}
                    </small>
                  )}
              </td>
              <td>
                {preview || !binaryAccuracyApplies(target)
                  ? '—'
                  : `${number(target.correct)} / ${number(target.total)}`}
              </td>
              <td>{preview ? '—' : outcomeCounts(target)}</td>
              <td>{number(target.failed)}</td>
              <td>{money(target.cost_usd)}</td>
              <td>{number(tokenTotal(target.tokens))}</td>
              <td>
                {seconds(target.latency_p50_s)} / {seconds(target.latency_p95_s)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </TableFrame>
  )
}

function sessionLatency(
  { p50, p95 }: { p50: number | null; p95: number | null },
  p95Assessable: boolean,
): string {
  const label = !p95Assessable && typeof p95 === 'number' ? ' (partial sample)' : ''
  return `${number(p50, 2)} / ${number(p95, 2)} ms${label}`
}

function SessionObservationDetails({ targets }: { targets: TargetMetrics[] }) {
  const observations = targets.flatMap((target) =>
    target.session_observation ? [{ id: target.id, metrics: target.session_observation }] : [],
  )
  if (!observations.length) return null

  return (
    <section className="mt-4 min-w-0">
      <h3 className={benchText.h3}>Session-routing observations</h3>
      {observations.map(({ id, metrics }) => (
        <div key={id} className="mt-3 flex min-w-0 flex-col gap-2">
          <h4 className={`${benchText.h4} font-mono text-xs`}>{id}</h4>
          <TableFrame>
            <table className={benchTable}>
              <thead>
                <tr>
                  <th>Sessions complete / planned</th>
                  <th>Turns attempted / planned</th>
                  <th>Turns completed</th>
                  <th>HTTP success rate</th>
                  <th>Latency p50 / p95</th>
                  <th>Model continuity</th>
                  <th>Tool-loop switch violations</th>
                  <th>Threshold validation</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>{`${number(metrics.completed_sessions)} / ${number(metrics.planned_sessions)}`}</td>
                  <td>{`${number(metrics.attempted_turns)} / ${number(metrics.planned_turns)}`}</td>
                  <td>{number(metrics.completed_turns)}</td>
                  <td>{percent(metrics.success_rate)}</td>
                  <td>{sessionLatency(metrics.latency_ms, metrics.latency_ms.p95_assessable)}</td>
                  <td>
                    {`${percent(metrics.selected_model_continuity_rate)} (${number(metrics.selected_model_transitions)} assessed transitions)`}
                  </td>
                  <td>
                    {`${number(metrics.tool_loop_switch_violations)} / ${number(metrics.assessed_tool_loop_transitions)} assessed`}
                  </td>
                  <td>{metrics.validation.status}</td>
                </tr>
              </tbody>
            </table>
          </TableFrame>
          <p className={benchText.muted}>
            Session recovery after a failed request was not measured. Idle resumption:{' '}
            {number(metrics.session_recovery.idle_resumption.successful)} HTTP successes of{' '}
            {number(metrics.session_recovery.idle_resumption.planned)} planned; the request reused
            the same session ID{' '}
            {number(metrics.session_recovery.idle_resumption.request_session_id_reused)} times.
            {metrics.unknown_turns > 0
              ? ` Outcome unknown for ${number(metrics.unknown_turns)} attempted turns.`
              : ''}
            {metrics.unknown_selected_model_turns > 0
              ? ` Selected model was unknown for ${number(metrics.unknown_selected_model_turns)} attempted turns.`
              : ''}
            {!metrics.usage_complete ? ' Usage is incomplete or unknown.' : ' Usage is complete.'}
            {` Cache evidence qualifications: ${
              Object.entries(metrics.cache_evidence_qualification_counts)
                .map(([qualification, count]) => `${qualification}: ${number(count)}`)
                .join(', ') || 'Unknown'
            }.`}
            {` Cache evidence unknown for ${number(metrics.cache_evidence_unknown_turns)} planned turns.`}
          </p>
          <Disclosure summary="Workload and Router response phases">
            <TableFrame>
              <table className={benchTable}>
                <thead>
                  <tr>
                    <th>Benchmark workload phase</th>
                    <th>Turns attempted / planned</th>
                    <th>HTTP successes</th>
                    <th>Latency p50 / p95</th>
                    <th>Sent-request phases</th>
                    <th>Observed Router response phases</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(metrics.phase_metrics).map(([phase, phaseMetrics]) => (
                    <tr key={phase}>
                      <th scope="row">{phase}</th>
                      <td>
                        {`${number(phaseMetrics.attempted_turns)} / ${number(phaseMetrics.planned_turns)}`}
                      </td>
                      <td>{number(phaseMetrics.http_successes)}</td>
                      <td>
                        {sessionLatency(phaseMetrics.latency_ms, metrics.latency_ms.p95_assessable)}
                      </td>
                      <td>
                        {Object.entries(phaseMetrics.request_phase_counts)
                          .map(([requestPhase, count]) => `${requestPhase}: ${number(count)}`)
                          .join(', ') || 'Unknown'}
                      </td>
                      <td>
                        {Object.entries(phaseMetrics.router_phase_counts)
                          .map(([routerPhase, count]) => `${routerPhase}: ${number(count)}`)
                          .join(', ') || 'Unknown'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </TableFrame>
          </Disclosure>
        </div>
      ))}
    </section>
  )
}

/** Targets as rows and benchmarks as columns; the best scored value per column is emphasized. */
function BenchmarkMatrix({
  run,
  report,
  benchmarks,
}: {
  run: Run
  report: Report
  benchmarks: string[]
}) {
  const running = active(run.status)
  const rows = report.benchmarks
  const targetIDs = [...new Set(rows.map((row) => row.id))]
  const cell = (target: string, benchmark: string) =>
    rows.find((row) => row.id === target && row.benchmark === benchmark)
  const best = Object.fromEntries(
    benchmarks.map((benchmark) => [
      benchmark,
      Math.max(...targetIDs.map((target) => benchmarkScore(cell(target, benchmark)) ?? -1)),
    ]),
  )
  return (
    <TableFrame>
      <table className={benchTable}>
        <thead>
          <tr>
            <th>Target</th>
            {benchmarks.map((benchmark) => (
              <th key={benchmark} className="text-right">
                {benchmarkTitle(benchmark)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {targetIDs.map((target) => (
            <tr key={target}>
              <th scope="row">{targetName(run.manifest, target)}</th>
              {benchmarks.map((benchmark) => {
                const row = cell(target, benchmark)
                const score = benchmarkScore(row)
                return (
                  <td
                    key={benchmark}
                    className={cn(
                      'text-right font-mono tabular-nums',
                      typeof score === 'number' && targetIDs.length > 1 && score === best[benchmark]
                        ? 'font-semibold text-foreground'
                        : 'text-muted-foreground',
                    )}
                  >
                    {!row ? (
                      '—'
                    ) : gradedQuality(row) ? (
                      <QualityScore target={row} running={running} />
                    ) : !binaryAccuracyApplies(row) ? (
                      'Not applicable'
                    ) : typeof score === 'number' ? (
                      percent(score)
                    ) : running ? (
                      'Pending'
                    ) : (
                      'Incomplete'
                    )}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </TableFrame>
  )
}

export default function RunResults({
  run,
  report,
  reportRead,
  visible,
  recovery,
  onRetry,
}: {
  run: Run
  report: Report | null
  reportRead: { loading: boolean; error: string }
  visible: boolean
  recovery?: ReactNode
  onRetry?: () => void
}) {
  const metrics = report?.summary.targets ?? run.summary?.targets ?? []
  const sessionTargets = report?.benchmarks.some((row) => row.session_observation)
    ? report.benchmarks
    : metrics
  const chartPoints =
    run.status === 'completed' && run.manifest.mode === 'live'
      ? metrics.flatMap((target) =>
          hasScoredOutcomes(target) &&
          typeof target.macro_accuracy === 'number' &&
          typeof target.cost_usd === 'number'
            ? [
                {
                  name: targetName(run.manifest, target.id),
                  quality: target.macro_accuracy * 100,
                  cost: target.cost_usd,
                  kind:
                    run.manifest.targets.find((item) => item.id === target.id)?.kind ??
                    ('single' as const),
                },
              ]
            : [],
        )
      : []
  const benchmarkIDs = [...new Set(report?.benchmarks.map((row) => row.benchmark) ?? [])]
  const hasWeighted =
    metrics.some((row) => row.weighted_rubric) ||
    report?.benchmarks.some((row) => row.weighted_rubric)
  const hasCredit =
    metrics.some((row) => row.token_coverage) ||
    report?.benchmarks.some((row) => row.token_coverage)
  return (
    <div className="flex min-w-0 flex-col gap-1">
      {recovery}
      {run.manifest.mode === 'preview' && (
        <Notice tone="info" as="p">
          Route preview only. This run provides routing diagnostics, not a capability score.
        </Notice>
      )}
      {run.manifest.mode === 'replay' && (
        <Notice tone="info" as="section">
          <h3>Diagnostic replay estimates</h3>
          <p>
            These estimates reuse saved answers. No new inference occurred. They are not a measured
            capability score, latency or cost-saving result.
          </p>
          <TableFrame>
            <table className={benchTable}>
              <thead>
                <tr>
                  <th>Target</th>
                  <th>Estimated macro accuracy</th>
                  <th>Estimated cost</th>
                  <th>Estimated latency p50</th>
                </tr>
              </thead>
              <tbody>
                {metrics.map((target) => (
                  <tr key={target.id}>
                    <th>{targetName(run.manifest, target.id)}</th>
                    <td>{percent(target.estimated_macro_accuracy)}</td>
                    <td>{money(target.estimated_cost_usd)}</td>
                    <td>{seconds(target.estimated_latency_p50_s)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </TableFrame>
        </Notice>
      )}
      <AccountingCorrection report={report} />
      <h3 id="run-targets" className={`${benchText.h3} mt-3`}>
        Target comparison
      </h3>
      <p className={benchText.muted}>
        Costs apply frozen per-token prices to recorded usage; they are not invoice or hardware-cost
        measurements.
      </p>
      {metrics.length ? (
        <MetricsTable
          manifest={run.manifest}
          targets={metrics}
          preview={run.manifest.mode === 'preview'}
          running={active(run.status)}
          summary
        />
      ) : reportRead.loading ? (
        <BenchLoading label="Loading report metrics…" lines={3} />
      ) : reportRead.error ? (
        <Notice tone="danger" as="div">
          <p>Report metrics are unavailable.</p>
          {onRetry ? (
            <div>
              <Button variant="outline" size="xs" onClick={onRetry}>
                Try again
              </Button>
            </div>
          ) : null}
        </Notice>
      ) : (
        <p className={`${benchText.muted} my-3`}>
          Summary metrics will appear as results are persisted.
        </p>
      )}
      <SessionObservationDetails targets={sessionTargets} />
      <p className={benchText.muted}>
        {hasWeighted
          ? 'Weighted rubric scores require every planned grade; a missing grade is not zero.'
          : hasCredit
            ? 'Task credit requires every planned grade; a missing grade is not zero.'
            : metrics.some((target) => !binaryAccuracyApplies(target))
              ? 'Binary accuracy does not apply to non-binary or mixed cohorts.'
              : 'Scores wait for every planned outcome; failures count as incorrect.'}{' '}
        Unknown usage and cost remain “—”; incomplete evidence cannot establish a cost saving.
      </p>
      {report && benchmarkIDs.length > 0 && run.manifest.mode !== 'preview' && (
        <>
          <h3 className={`${benchText.h3} mt-4`}>
            {hasWeighted || hasCredit ? 'Scores by benchmark' : 'Accuracy by benchmark'}
          </h3>
          <BenchmarkMatrix run={run} report={report} benchmarks={benchmarkIDs} />
          <Disclosure summary="Benchmark results">
            <div className="flex flex-col gap-2">
              {benchmarkIDs.map((benchmark) => (
                <div key={benchmark} className="min-w-0">
                  <h4 className={`${benchText.h4} font-mono text-xs`}>{benchmark}</h4>
                  <MetricsTable
                    manifest={run.manifest}
                    targets={report.benchmarks.filter((row) => row.benchmark === benchmark)}
                    preview={false}
                    running={active(run.status)}
                  />
                </div>
              ))}
            </div>
          </Disclosure>
        </>
      )}
      <DatasetExposure
        benchmarks={report?.provenance.dataset?.benchmarks ?? run.manifest.dataset?.benchmarks}
        preparation={report?.provenance.dataset?.preparation ?? run.manifest.dataset?.preparation}
      />
      {visible && report && run.status === 'completed' && run.manifest.mode === 'live' && (
        <QualityCostChart points={chartPoints} costBasis="subject" />
      )}
      {run.manifest.mode === 'live' && report && (
        <OutputDiagnostics targets={report.summary.targets} manifest={run.manifest} />
      )}
      {(report || metrics.length > 0) && (
        <div className="mt-4 grid min-w-0 grid-cols-1 gap-4 lg:grid-cols-2">
          <RoutingBars
            title="Selected models"
            entries={reportDistribution(metrics, 'selected_models', run.manifest)}
          />
          <RoutingBars
            title="Matched decisions"
            entries={reportDistribution(metrics, 'decisions', run.manifest)}
          />
        </div>
      )}
      {run.manifest.mode !== 'live' && (report || metrics.length > 0) && (
        <>
          {metrics.some((target) => (target.selection_statuses?.execution_required ?? 0) > 0) && (
            <Notice tone="warning" as="p">
              Some model selections require live execution. Preview can identify the matched
              decision, but does not determine the model for these cases.
            </Notice>
          )}
          <div className="mt-4 grid min-w-0 grid-cols-1 gap-4 lg:grid-cols-2">
            <RoutingBars
              title="Selection status"
              entries={reportDistribution(metrics, 'selection_statuses', run.manifest)}
            />
            <RoutingBars
              title="Selection explanation"
              entries={reportDistribution(metrics, 'selection_reasons', run.manifest)}
            />
          </div>
        </>
      )}
      <Disclosure summary="Token buckets and evaluation overhead">
        <TableFrame className="my-0">
          <table className={benchTable}>
            <thead>
              <tr>
                <th>Target</th>
                <th>Input</th>
                <th>Cache read</th>
                <th>Cache write</th>
                <th>Output</th>
                <th>Subject calls</th>
                <th>Simulator / judge cost</th>
                <th>Total spend</th>
                <th>Cache-neutral estimate</th>
                <th>TTFT p50</th>
                <th>Sum request time</th>
              </tr>
            </thead>
            <tbody>
              {metrics.map((target) => {
                const usage = typeof target.tokens === 'object' ? target.tokens : null
                return (
                  <tr key={target.id}>
                    <th>{targetName(run.manifest, target.id)}</th>
                    {[
                      'input_tokens',
                      'cached_input_tokens',
                      'cache_write_tokens',
                      'output_tokens',
                    ].map((key) => (
                      <td key={key}>{number(usage?.[key])}</td>
                    ))}
                    <td>{number(target.call_count)}</td>
                    <td>{money(target.evaluation_cost_usd)}</td>
                    <td>{money(target.total_spend_usd)}</td>
                    <td>{money(target.cache_neutral_cost_usd)}</td>
                    <td>{seconds(target.ttft_p50_s)}</td>
                    <td>{seconds(target.request_time_sum_s)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </TableFrame>
      </Disclosure>
      <Disclosure summary="Cost and timing interpretation">
        <p className={benchText.muted}>
          “—” means unrecorded or unknown, not zero. Cost is reported model usage; simulator and
          judge overhead remain separate in the report. Wall time is elapsed run time, not the sum
          of request durations.
        </p>
        <p className={`${benchText.muted} mt-2`}>
          Cache-neutral estimates reprice every prompt token at the frozen fresh-input rate plus
          output. This counterfactual excludes cache discounts and premiums; it is neither billed
          spend nor a measured cache-free run.
        </p>
      </Disclosure>
      {!!report?.limitations.length && (
        <Notice tone="neutral" as="aside">
          <p>{report.limitations[0]}</p>
        </Notice>
      )}
    </div>
  )
}
