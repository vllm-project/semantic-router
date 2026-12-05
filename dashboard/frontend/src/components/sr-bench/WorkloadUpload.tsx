import { useEffect, useRef, useState } from 'react'
import { workloadDatasetApi, type UploadPreview, type UploadRow } from './workloadApi'
import styles from './WorkloadWorkspace.module.css'
import workload from './WorkloadWorkspace.module.css'

export interface ReviewedUpload {
  text: string
  preview: UploadPreview
  selected: Set<string>
}

const statusLabels: Record<UploadRow['status'], string> = {
  replayable: 'Replayable',
  duplicate: 'Duplicate',
  rejected: 'Rejected',
  not_replayable: 'Cannot replay',
}
const example = {
  schema_version: 'sr-workload-v1',
  event_id: 'example-1',
  trace_id: 'example-1',
  span_id: 'example-1',
  timestamp: '2026-01-01T00:00:00Z',
  model: 'my-model',
  capture_content: true,
  status: 'completed',
  request: { messages: [{ role: 'user', content: 'What is 2 + 2?' }] },
}

export default function WorkloadUpload({
  project,
  value,
  onChange,
  disabled,
}: {
  project: string
  value?: ReviewedUpload
  onChange: (value?: ReviewedUpload) => void
  disabled: boolean
}) {
  const [file, setFile] = useState<File>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const active = useRef<AbortController>()
  useEffect(() => () => active.current?.abort(), [])

  async function preview() {
    if (!file) return
    if (file.size > 1024 * 1024) {
      setError('Choose a JSONL file no larger than 1 MiB.')
      return
    }
    active.current?.abort()
    const controller = new AbortController()
    active.current = controller
    setBusy(true)
    setError('')
    onChange(undefined)
    try {
      const text = await new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer())
      const result = await workloadDatasetApi.preview(project, text, controller.signal)
      if (controller.signal.aborted) return
      onChange({
        text,
        preview: result,
        selected: new Set(
          result.rows.flatMap((row) =>
            row.status === 'replayable' && row.event_id ? [row.event_id] : [],
          ),
        ),
      })
    } catch (cause) {
      if (!controller.signal.aborted) setError(String(cause))
    } finally {
      if (!controller.signal.aborted) setBusy(false)
    }
  }

  return (
    <section className={styles.panel} aria-labelledby="workload-upload">
      <h2 id="workload-upload">Upload JSONL</h2>
      <p>
        Use one <code>sr-workload-v1</code> capture event per line, up to 500 records and 1 MiB.
        Preview checks replay eligibility before you save.
      </p>
      <details>
        <summary>Example JSONL record</summary>
        <pre className={workload.code}>{JSON.stringify(example)}</pre>
        <a
          download="workload-example.jsonl"
          href={`data:application/jsonl;charset=utf-8,${encodeURIComponent(JSON.stringify(example) + '\n')}`}
        >
          Download example
        </a>
      </details>
      <div className={workload.form}>
        <label className={workload.field}>
          JSONL file
          <input
            type="file"
            accept=".jsonl,.ndjson"
            disabled={busy || disabled}
            onChange={(event) => {
              setFile(event.target.files?.[0])
              setError('')
              onChange(undefined)
            }}
          />
        </label>
        <button disabled={!file || busy || disabled} onClick={() => void preview()}>
          {busy ? 'Checking records…' : 'Preview upload'}
        </button>
      </div>
      {error && <p role="alert">{error}</p>}
      {value && (
        <>
          <p role="status">
            {Object.entries(statusLabels)
              .map(
                ([status, label]) =>
                  `${label}: ${value.preview.counts[status as UploadRow['status']]}`,
              )
              .join(' · ')}
          </p>
          <div className={workload.uploadRows}>
            {value.preview.rows.map((row) => {
              const id = row.event_id
              return (
                <div className={workload.trace} key={row.line}>
                  <label>
                    <input
                      type="checkbox"
                      disabled={disabled || !id || row.status !== 'replayable'}
                      checked={row.status === 'replayable' && !!id && value.selected.has(id)}
                      onChange={(event) => {
                        if (!id) return
                        const selected = new Set(value.selected)
                        if (event.target.checked) selected.add(id)
                        else selected.delete(id)
                        onChange({ ...value, selected })
                      }}
                    />{' '}
                    Line {row.line} · {statusLabels[row.status]}
                    {id && (
                      <>
                        {' '}
                        · <code>{id}</code>
                      </>
                    )}
                  </label>
                  {row.model && <span> · {row.model}</span>}
                  {row.reasons.length > 0 && (
                    <div>{row.reasons.map((reason) => reason.replace(/_/g, ' ')).join(', ')}</div>
                  )}
                </div>
              )
            })}
          </div>
        </>
      )}
    </section>
  )
}
