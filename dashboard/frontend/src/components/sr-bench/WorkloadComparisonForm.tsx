import { useState, type FormEvent } from 'react'
import {
  workloadComparisonApi,
  type ComparisonConfig,
  type ComparisonReview,
  type ComparisonPlan,
  type WorkloadDataset,
  type WorkloadTarget,
} from './workloadApi'
import styles from './WorkloadWorkspace.module.css'
import css from './WorkloadWorkspace.module.css'

export default function WorkloadComparisonForm({
  project,
  datasets,
  targets,
  submit,
  pending,
  busy,
  initial,
}: {
  project: string
  datasets: WorkloadDataset[]
  targets: WorkloadTarget[]
  submit: (planId: string) => Promise<void>
  pending: boolean
  busy: boolean
  initial?: ComparisonPlan
}) {
  const baselineTargets = targets.filter((target) => target.kind === 'single')
  const routerTargets = targets.filter((target) => target.kind === 'mom' && target.config_hash)
  const [review, setReview] = useState<ComparisonReview>()
  const [checking, setChecking] = useState(false)
  const [error, setError] = useState('')
  const [priced, setPriced] = useState(initial ? initial.limits.max_cost_usd !== null : true)
  const [scoring, setScoring] = useState<ComparisonConfig['scorer']>(
    initial?.scorer ?? 'diagnostic',
  )

  async function reviewPlan(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (checking || busy || pending) return
    const values = new FormData(event.currentTarget)
    const value = (key: string) => String(values.get(key) ?? '')
    setChecking(true)
    setReview(undefined)
    setError('')
    try {
      setReview(
        await workloadComparisonApi.review(project, {
          name: value('name').trim() || 'Workload comparison',
          dataset_id: value('dataset'),
          baseline: value('baseline'),
          router: value('router'),
          scorer: scoring,
          ...(scoring === 'pairwise_judge' ? { judge: value('judge') } : {}),
          critical_slices: value('critical')
            .split('\n')
            .map((tag) => tag.trim())
            .filter(Boolean),
          thresholds: {
            min_cases: Number(value('minCases')),
            quality_margin: Number(value('margin')) / 100,
            min_savings: Number(value('savings')) / 100,
            max_p95_s: Number(value('latency')),
          },
          split: value('split') as ComparisonConfig['split'],
          limits: {
            max_output_tokens: Number(value('tokens')),
            max_run_seconds: Number(value('seconds')),
            max_cost_usd: priced ? Number(value('budget')) : null,
          },
        }),
      )
    } catch (cause) {
      setError(String(cause))
    } finally {
      setChecking(false)
    }
  }

  if (!datasets.length) return <p>Save a workload dataset to start a comparison.</p>
  if (!baselineTargets.length || !routerTargets.length)
    return (
      <p>
        Register a single-model target and a router target with its active config hash using{' '}
        <code>vllm-sr benchmark target register --file targets.json</code>. Then refresh
        comparisons.
      </p>
    )

  return (
    <>
      <form onSubmit={reviewPlan} onChange={() => setReview(undefined)}>
        <fieldset className={css.datasetFields} disabled={checking || busy || pending}>
          <div className={css.comparisonGrid}>
            <label className={css.field}>
              Saved dataset
              <select required name="dataset" defaultValue={initial?.dataset_id ?? ''}>
                <option value="">Choose a dataset</option>
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} · {d.case_count} cases
                  </option>
                ))}
              </select>
            </label>
            <label className={css.field}>
              Comparison name
              <input name="name" maxLength={120} placeholder="Workload comparison" />
            </label>
            <label className={css.field}>
              Fixed model
              <select
                name="baseline"
                defaultValue={initial?.targets.baseline.id ?? baselineTargets[0].id}
              >
                {baselineTargets.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.id} · {t.model}
                  </option>
                ))}
              </select>
            </label>
            <label className={css.field}>
              Router target
              <select
                name="router"
                defaultValue={initial?.targets.router.id ?? routerTargets[0].id}
              >
                {routerTargets.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.id} · {t.model}
                  </option>
                ))}
              </select>
            </label>
            <label className={css.field}>
              Dataset split
              <select name="split" defaultValue={initial?.split ?? 'all'}>
                <option value="all">All cases (exploratory)</option>
                <option value="dev">Saved development split</option>
                <option value="holdout">Saved holdout split</option>
              </select>
            </label>
            <label className={css.field}>
              Scoring
              <select
                name="scorer"
                value={scoring}
                onChange={(event) => setScoring(event.target.value as ComparisonConfig['scorer'])}
              >
                <option value="diagnostic">Diagnostics only</option>
                <option value="exact_match">Exact match against saved answers</option>
                <option value="pairwise_judge">Blind answer preference judge</option>
              </select>
            </label>
            {scoring === 'pairwise_judge' && (
              <label className={css.field}>
                Judge target
                <select
                  name="judge"
                  defaultValue={initial?.targets.judge?.id ?? baselineTargets[0].id}
                >
                  {baselineTargets.map((target) => (
                    <option key={target.id} value={target.id}>
                      {target.id} · {target.model}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>
          <details>
            <summary>Adoption criteria</summary>
            <div className={css.comparisonGrid}>
              <label className={css.field}>
                Minimum scored pairs
                <input
                  type="number"
                  required
                  name="minCases"
                  min={2}
                  max={2000}
                  defaultValue={initial?.thresholds?.min_cases ?? 20}
                />
              </label>
              <label className={css.field}>
                Allowed quality loss (percentage points)
                <input
                  type="number"
                  required
                  name="margin"
                  min={0}
                  max={100}
                  step="any"
                  defaultValue={(initial?.thresholds?.quality_margin ?? 0.02) * 100}
                />
              </label>
              <label className={css.field}>
                Minimum cost savings (%)
                <input
                  type="number"
                  required
                  name="savings"
                  min={0}
                  max={100}
                  step="any"
                  defaultValue={(initial?.thresholds?.min_savings ?? 0.2) * 100}
                />
              </label>
              <label className={css.field}>
                Maximum router p95 (seconds)
                <input
                  type="number"
                  required
                  name="latency"
                  min={0}
                  step="any"
                  defaultValue={initial?.thresholds?.max_p95_s ?? 10}
                />
              </label>
              <label className={css.field}>
                Critical slices, one tag=value per line
                <textarea
                  name="critical"
                  defaultValue={initial?.critical_slices?.join('\n')}
                  rows={2}
                  placeholder="task=arithmetic"
                />
              </label>
            </div>
          </details>
          <details>
            <summary>Run limits</summary>
            <div className={css.form}>
              <label className={css.field}>
                Output tokens per call
                <input
                  type="number"
                  name="tokens"
                  defaultValue={initial?.limits.max_output_tokens ?? 256}
                  min={1}
                  max={32768}
                  required
                />
              </label>
              <label className={css.field}>
                Run time limit (seconds)
                <input
                  type="number"
                  name="seconds"
                  defaultValue={initial?.limits.max_run_seconds ?? 300}
                  min={1}
                  max={86400}
                  required
                />
              </label>
              {priced && (
                <label className={css.field}>
                  Estimated budget (USD)
                  <input
                    type="number"
                    name="budget"
                    defaultValue={initial?.limits.max_cost_usd ?? 5}
                    min={0.01}
                    step="any"
                    required
                  />
                </label>
              )}
            </div>
            <label>
              <input
                type="checkbox"
                checked={!priced}
                onChange={(event) => setPriced(!event.target.checked)}
              />{' '}
              Allow calls without a USD budget
            </label>
          </details>
          <button className={styles.primary}>
            {checking ? 'Reviewing…' : 'Review comparison'}
          </button>
        </fieldset>
      </form>
      {error && <p role="alert">{error}</p>}
      {review && (
        <div className={css.trace}>
          <h3>Reviewed comparison</h3>
          <p>
            {review.preflight.case_count} cases · up to {review.preflight.model_calls_per_attempt}{' '}
            model calls · {review.plan.limits.max_output_tokens} output tokens per call
          </p>
          <p>
            Fixed: {review.plan.targets.baseline.model} · Router: {review.plan.targets.router.model}{' '}
            · Config <code className={css.digest}>{review.plan.targets.router.config_hash}</code>
          </p>
          <p>
            Dataset snapshot <code className={css.digest}>{review.plan.dataset_sha256}</code>
          </p>
          <p>
            {review.plan.limits.max_cost_usd === null
              ? 'No USD budget. The selected providers may charge for replay.'
              : `Estimated budget up to $${review.plan.limits.max_cost_usd}.`}
          </p>
          {review.preflight.subject_reservations_usd != null && (
            <p>
              Estimated reservation across both paths: $
              {review.preflight.subject_reservations_usd.toFixed(6)}.
            </p>
          )}
          <p>Replay sends saved requests to the selected targets. {review.preflight.notice}</p>
          {review.preflight.targets.map((check) => (
            <p key={check.role}>
              {check.role === 'baseline' ? 'Fixed model' : 'Router'} ·{' '}
              {check.reachable ? 'Reachable' : 'Unreachable'}
            </p>
          ))}
          <button
            disabled={busy || pending || !review.id}
            className={styles.primary}
            onClick={() => {
              if (review.id) void submit(review.id).then(() => setReview(undefined))
            }}
          >
            Start evaluation
          </button>
        </div>
      )}
    </>
  )
}
