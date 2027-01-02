import { useEffect, useState } from 'react'
import { workloadComparisonApi, type ComparisonPage } from './workloadApi'
import type { ComparisonPlan } from './workloadApi'
import css from './WorkloadWorkspace.module.css'

const active = (status: string) => status === 'queued' || status === 'running'
const dollars = (amount: number) =>
  '$' + amount.toLocaleString(undefined, { maximumFractionDigits: 8 })
export default function WorkloadComparisonResult({
  project,
  run,
  canRun,
  rerun,
}: {
  project: string
  run: string
  canRun: boolean
  rerun: (plan: ComparisonPlan) => void
}) {
  const [data, setData] = useState<ComparisonPage>()
  const [refresh, setRefresh] = useState(0)
  const [error, setError] = useState('')
  const [cancelling, setCancelling] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function load() {
      try {
        const result = await workloadComparisonApi.get(project, run, 0, controller.signal)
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
  }, [project, run, refresh])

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
            <>{canRun && <button onClick={() => rerun(data.plan)}>Reuse run settings</button>}</>
          )}
        </>
      )}
    </div>
  )
}
