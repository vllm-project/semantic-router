import { useEffect, useState } from 'react'
import { workloadDatasetApi, type DatasetPage, type WorkloadDataset } from './workloadApi'
import styles from './WorkloadWorkspace.module.css'
import workload from './WorkloadWorkspace.module.css'

function lookup<T>(values: Record<string, T> | undefined, id: string): T | undefined {
  return values && Object.prototype.hasOwnProperty.call(values, id) ? values[id] : undefined
}

export default function WorkloadSavedDatasets({
  project,
  revision,
}: {
  project: string
  revision: number
}) {
  const [datasets, setDatasets] = useState<WorkloadDataset[]>()
  const [selected, setSelected] = useState('')
  const [offset, setOffset] = useState(0)
  const [page, setPage] = useState<DatasetPage>()
  const [listError, setListError] = useState('')
  const [pageError, setPageError] = useState('')
  const [refresh, setRefresh] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    void workloadDatasetApi
      .list(project, controller.signal)
      .then((result) => {
        if (controller.signal.aborted) return
        setDatasets(result.datasets)
        setListError('')
      })
      .catch((cause) => {
        if (!controller.signal.aborted) setListError(String(cause))
      })
    return () => controller.abort()
  }, [project, revision, refresh])

  useEffect(() => {
    if (!selected) return
    const controller = new AbortController()
    void workloadDatasetApi
      .get(project, selected, offset, controller.signal)
      .then((result) => {
        if (controller.signal.aborted) return
        setPage(result)
        setPageError('')
      })
      .catch((cause) => {
        if (!controller.signal.aborted) setPageError(String(cause))
      })
    return () => controller.abort()
  }, [project, selected, offset, refresh])

  function open(id: string, start = 0) {
    setPage(undefined)
    setPageError('')
    setSelected(id)
    setOffset(start)
    setRefresh((current) => current + 1)
  }

  return (
    <section className={styles.panel} aria-labelledby="workload-saved-datasets">
      <div className={styles.sectionHeading}>
        <h2 id="workload-saved-datasets">Saved datasets</h2>
        <button onClick={() => setRefresh((current) => current + 1)}>Refresh datasets</button>
      </div>
      {listError && <p role="alert">{listError}</p>}
      {!datasets && !listError && <p role="status">Loading datasets…</p>}
      {datasets?.length === 0 && <p>Saved dataset versions appear here.</p>}
      {datasets && datasets.length > 0 && (
        <label className={workload.field}>
          Dataset version
          <select
            aria-label="Dataset version"
            value={selected}
            onChange={(event) => open(event.target.value)}
          >
            <option value="">Choose a version to inspect</option>
            {datasets.map((dataset) => (
              <option key={dataset.id} value={dataset.id}>
                {dataset.name} · {dataset.case_count} cases ·{' '}
                {new Date(dataset.created_at).toLocaleString()}
              </option>
            ))}
          </select>
        </label>
      )}
      {pageError && <p role="alert">{pageError}</p>}
      {selected && !page && !pageError && <p role="status">Loading cases…</p>}
      {page && (
        <>
          <p>
            {page.case_count} cases ·{' '}
            {page.curation
              ? `${page.curation.sources.captured_count} captured · ${page.curation.sources.uploaded_count} uploaded`
              : 'Saved before source breakdown was available'}
          </p>
          {page.split_counts && (
            <p>
              {page.split_counts.dev} development cases · {page.split_counts.holdout} holdout cases
              hidden
            </p>
          )}
          <p>
            Snapshot <code className={workload.digest}>{page.sha256}</code>
          </p>
          {page.cases.map((item) => (
            <details className={workload.trace} key={item.event_id}>
              <summary>
                {item.event_id} · {item.model} ·{' '}
                {lookup(page.curation?.membership, item.event_id) ?? 'exploratory'}
              </summary>
              <pre className={workload.code}>{JSON.stringify(item.request, null, 2)}</pre>
              {lookup(page.curation?.references, item.event_id) && (
                <p>Expected answer: {lookup(page.curation?.references, item.event_id)}</p>
              )}
            </details>
          ))}
          <div className={workload.form}>
            {offset > 0 && (
              <button onClick={() => open(selected, Math.max(0, offset - 20))}>
                Previous cases
              </button>
            )}
            {page.next_offset !== null && (
              <button onClick={() => open(selected, page.next_offset ?? 0)}>Next cases</button>
            )}
          </div>
        </>
      )}
    </section>
  )
}
