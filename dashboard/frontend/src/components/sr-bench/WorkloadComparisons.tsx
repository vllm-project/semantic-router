import { useEffect, useState } from 'react'
import WorkloadComparisonForm from './WorkloadComparisonForm'
import WorkloadIterations from './WorkloadIterations'
import WorkloadComparisonResult from './WorkloadComparisonResult'
import {
  workloadComparisonApi,
  workloadDatasetApi,
  type WorkloadDataset,
  type ComparisonPlan,
  type WorkloadRun,
  type WorkloadTarget,
} from './workloadApi'
import styles from './WorkloadWorkspace.module.css'
import css from './WorkloadWorkspace.module.css'

interface Submission {
  planId: string
  key: string
}

function readPending(storageKey: string): Submission | undefined {
  try {
    const value = JSON.parse(sessionStorage.getItem(storageKey) ?? 'null') as Submission | null
    if (value && typeof value.planId === 'string' && typeof value.key === 'string') return value
  } catch {
    // An unavailable browser store must not hide existing run history.
  }
}

export default function WorkloadComparisons({
  project,
  revision,
  canRun,
  canWrite,
}: {
  project: string
  revision: number
  canRun: boolean
  canWrite: boolean
}) {
  const storageKey = `vsr.workloads.pending.${project}`
  const [pending, setPending] = useState(() => readPending(storageKey))
  const [catalog, setCatalog] = useState<{
    datasets: WorkloadDataset[]
    targets: WorkloadTarget[]
  }>()
  const [runs, setRuns] = useState<WorkloadRun[]>([])
  const [selected, setSelected] = useState('')
  const [template, setTemplate] = useState<{ plan: ComparisonPlan; revision: number }>()
  const [catalogError, setCatalogError] = useState('')
  const [listError, setListError] = useState('')
  const [submitError, setSubmitError] = useState('')
  const [busy, setBusy] = useState(false)
  const [refresh, setRefresh] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    void Promise.all([
      workloadDatasetApi.list(project, controller.signal),
      workloadComparisonApi.targets(controller.signal),
    ])
      .then(([datasetList, targetList]) => {
        if (controller.signal.aborted) return
        setCatalog({ datasets: datasetList.datasets, targets: targetList.targets })
        setCatalogError('')
      })
      .catch((cause) => {
        if (!controller.signal.aborted) setCatalogError(String(cause))
      })
    return () => controller.abort()
  }, [project, revision, refresh])

  useEffect(() => {
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function loadRuns() {
      try {
        const result = await workloadComparisonApi.list(project, controller.signal)
        if (controller.signal.aborted) return
        setRuns(result.runs)
        setListError('')
        if (result.runs.some((run) => run.status === 'queued' || run.status === 'running')) {
          timer = setTimeout(() => void loadRuns(), 1500)
        }
      } catch (cause) {
        if (!controller.signal.aborted) setListError(String(cause))
      }
    }
    void loadRuns()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [project, refresh])

  async function deliver(intent: Submission) {
    if (busy || !canRun) return
    setBusy(true)
    setSubmitError('')
    try {
      sessionStorage.setItem(storageKey, JSON.stringify(intent))
      setPending(intent)
      const run = await workloadComparisonApi.start(project, intent.planId, intent.key)
      setSelected(run.id)
      setPending(undefined)
      sessionStorage.removeItem(storageKey)
      setRefresh((current) => current + 1)
    } catch (cause) {
      setSubmitError(String(cause))
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className={styles.panel} aria-labelledby="workload-comparisons">
      <div className={styles.sectionHeading}>
        <h2 id="workload-comparisons">Compare fixed model and router</h2>
        <button onClick={() => setRefresh((current) => current + 1)}>Refresh comparisons</button>
      </div>
      {catalogError && <p role="alert">{catalogError}</p>}
      {!catalog && !catalogError && (
        <p role="status">Loading saved datasets and registered targets…</p>
      )}
      {canRun && catalog && (
        <WorkloadComparisonForm
          key={template?.revision ?? 0}
          initial={template?.plan}
          project={project}
          datasets={catalog.datasets}
          targets={catalog.targets}
          pending={!!pending}
          busy={busy}
          submit={(planId) => deliver({ planId, key: crypto.randomUUID() })}
        />
      )}
      {!canRun && <p>Evaluation run access is required to start a comparison.</p>}
      {submitError && <p role="alert">{submitError}</p>}
      {pending && (
        <p>
          <button disabled={busy || !canRun} onClick={() => void deliver(pending)}>
            {busy ? 'Submitting…' : 'Check or retry the same submission'}
          </button>
        </p>
      )}
      <h3>Comparison runs</h3>
      {listError && <p role="alert">{listError}</p>}
      {runs.length > 0 ? (
        <label className={css.field}>
          Comparison run
          <select
            aria-label="Comparison run"
            value={selected}
            onChange={(event) => setSelected(event.target.value)}
          >
            <option value="">Choose a run to inspect</option>
            {runs.map((run) => (
              <option key={run.id} value={run.id}>
                {run.name} · {run.status} · {run.finished}/{run.total} cases
              </option>
            ))}
          </select>
        </label>
      ) : (
        !listError && <p>Saved runs appear here.</p>
      )}
      <WorkloadIterations project={project} runs={runs} openRun={setSelected} />
      {selected && (
        <WorkloadComparisonResult
          key={selected}
          project={project}
          run={selected}
          canRun={canRun}
          canWrite={canWrite}
          rerun={(plan) => {
            setTemplate((previous) => ({ plan, revision: (previous?.revision ?? 0) + 1 }))
            setRefresh((current) => current + 1)
            document.getElementById('workload-comparisons')?.scrollIntoView()
          }}
        />
      )}
    </section>
  )
}
