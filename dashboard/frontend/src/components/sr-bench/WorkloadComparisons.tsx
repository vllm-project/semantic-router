import { useEffect, useState } from 'react'
import WorkloadComparisonForm from './WorkloadComparisonForm'
import {
  workloadComparisonApi,
  workloadDatasetApi,
  type WorkloadDataset,
  type WorkloadTarget,
} from './workloadApi'
import styles from './WorkloadWorkspace.module.css'

export default function WorkloadComparisons({
  project,
  revision,
  canRun,
}: {
  project: string
  revision: number
  canRun: boolean
  canWrite: boolean
}) {
  const [catalog, setCatalog] = useState<{
    datasets: WorkloadDataset[]
    targets: WorkloadTarget[]
  }>()
  const [catalogError, setCatalogError] = useState('')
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
  }, [project, revision])

  return (
    <section className={styles.panel} aria-labelledby="workload-comparisons">
      <h2 id="workload-comparisons">Review a comparison plan</h2>
      {catalogError && <p role="alert">{catalogError}</p>}
      {!catalog && !catalogError && (
        <p role="status">Loading saved datasets and registered targets…</p>
      )}
      {canRun && catalog && (
        <WorkloadComparisonForm
          project={project}
          datasets={catalog.datasets}
          targets={catalog.targets}
        />
      )}
      {!canRun && <p role="status">Evaluation run access is required to prepare a comparison.</p>}
    </section>
  )
}
