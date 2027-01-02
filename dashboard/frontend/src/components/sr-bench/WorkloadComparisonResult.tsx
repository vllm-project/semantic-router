import { useEffect, useState } from 'react'
import { workloadComparisonApi, type ComparisonArm, type ComparisonPage } from './workloadApi'
import WorkloadRunOverview from './WorkloadRunOverview'
import type { ComparisonPlan } from './workloadApi'
import css from './WorkloadWorkspace.module.css'

const active = (status: string) => status === 'queued' || status === 'running'
const dollars = (amount: number) =>
  '$' + amount.toLocaleString(undefined, { maximumFractionDigits: 8 })
const elapsed = (seconds: number | null) =>
  seconds == null ? 'Unavailable' : `${Math.round(seconds * 1000)} ms`

function Answer({ title, arm, score }: { title: string; arm?: ComparisonArm; score?: number }) {
  return (
    <section className={css.answer}>
      <h4>{title}</h4>
      {!arm ? (
        <p>Answer unavailable</p>
      ) : (
        <>
          <p>
            {arm.selected_model ?? arm.model ?? 'Model unavailable'} · {arm.status}
            {arm.decision && (
              <>
                {' '}
                · Decision <code>{arm.decision}</code>
              </>
            )}
          </p>
          {arm.final && <div className={css.answerText}>{arm.final}</div>}
          {arm.error && <p>{arm.error}</p>}
          <dl>
            <dt>Latency</dt>
            <dd>{elapsed(arm.latency_s)}</dd>
            <dt>Time to first token</dt>
            <dd>{elapsed(arm.ttft_s)}</dd>
            <dt>Cost</dt>
            <dd>{arm.cost_usd == null ? 'Unknown' : dollars(arm.cost_usd)}</dd>
            {score !== undefined && (
              <>
                <dt>Exact match</dt>
                <dd>{score === 1 ? 'Match' : 'Mismatch'}</dd>
              </>
            )}
          </dl>
          {arm.usage && (
            <details>
              <summary>Token usage</summary>
              <ul>
                {Object.entries(arm.usage).map(([key, count]) => (
                  <li key={key}>
                    {key.replace(/_/g, ' ')}: {count}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </>
      )}
    </section>
  )
}

export default function WorkloadComparisonResult({
  project,
  run,
  canRun,
  canWrite,
  rerun,
}: {
  project: string
  run: string
  canRun: boolean
  canWrite: boolean
  rerun: (plan: ComparisonPlan) => void
}) {
  const [data, setData] = useState<ComparisonPage>()
  const [offset, setOffset] = useState(0)
  const [refresh, setRefresh] = useState(0)
  const [error, setError] = useState('')
  const [cancelling, setCancelling] = useState(false)
  const [inspect, setInspect] = useState('')
  useEffect(() => {
    if (!inspect || !data) return
    document.getElementById(`workload-case-${inspect}`)?.focus()
  }, [data, inspect])

  useEffect(() => {
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function load() {
      try {
        const result = await workloadComparisonApi.get(project, run, offset, controller.signal)
        if (controller.signal.aborted) return
        setData(result)
        setError('')
        if (active(result.status) || result.finished < result.total)
          timer = setTimeout(() => void load(), 1500)
      } catch (cause) {
        if (!controller.signal.aborted) setError(String(cause))
      }
    }
    void load()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [project, run, offset, refresh])

  async function cancel() {
    setCancelling(true)
    try {
      await workloadComparisonApi.cancel(project, run)
      setRefresh((current) => current + 1)
    } catch (cause) {
      setError(String(cause))
    } finally {
      setCancelling(false)
    }
  }

  return (
    <div className={css.trace}>
      {error && (
        <p role="alert">
          {error}{' '}
          <button onClick={() => setRefresh((current) => current + 1)}>Refresh results</button>
        </p>
      )}
      {!data && !error && <p role="status">Loading comparison…</p>}
      {data && (
        <>
          <h3>{data.plan.name}</h3>
          <p role="status">
            {data.status} · {data.finished}/{data.total} cases finished
          </p>
          <p>
            {data.spend.calls} calls · {dollars(data.spend.known_cost_usd)} known spend
            {data.spend.unknown_calls > 0 && (
              <> · {data.spend.unknown_calls} calls with unknown cost</>
            )}
          </p>
          {data.stop_reason && <p>{data.stop_reason.replace(/_/g, ' ')}</p>}
          {data.plan.scorer === 'diagnostic' && (
            <p>Diagnostics only. This run does not score answer quality.</p>
          )}
          {canRun && active(data.status) && (
            <button disabled={cancelling} onClick={() => void cancel()}>
              {cancelling ? 'Cancelling…' : 'Cancel evaluation'}
            </button>
          )}
          {!active(data.status) && data.finished === data.total && (
            <>
              {canRun && <button onClick={() => rerun(data.plan)}>Reuse run settings</button>}
              <WorkloadRunOverview
                project={project}
                run={run}
                canWrite={canWrite}
                inspect={(position, eventId) => {
                  setInspect(eventId)
                  if (position !== offset) setOffset(position)
                }}
              />
            </>
          )}
          {data.cases.map((item) => (
            <details key={item.event_id} className={css.trace} open>
              <summary id={`workload-case-${item.event_id}`}>
                {item.event_id} · {item.status}
              </summary>
              {item.error && <p>{item.error}</p>}
              <details>
                <summary>Request messages</summary>
                <pre className={css.code}>{JSON.stringify(item.messages, null, 2)}</pre>
              </details>
              {item.quality?.reference && <p>Expected answer: {item.quality.reference}</p>}
              <div className={css.comparisonGrid}>
                <Answer
                  title="Fixed model"
                  arm={item.arms.baseline}
                  score={item.quality?.baseline}
                />
                <Answer title="Router" arm={item.arms.router} score={item.quality?.router} />
              </div>
            </details>
          ))}
          <div className={css.form}>
            {offset > 0 && (
              <button
                onClick={() => {
                  setData(undefined)
                  setOffset(offset - 10)
                }}
              >
                Previous pairs
              </button>
            )}
            {data.next_offset != null && (
              <button
                onClick={() => {
                  setOffset(data.next_offset ?? 0)
                  setData(undefined)
                }}
              >
                Next pairs
              </button>
            )}
          </div>
        </>
      )}
    </div>
  )
}
