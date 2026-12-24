import { useState } from 'react'
import { workloadProjectApi, type Project } from './workloadApi'
import css from './WorkloadWorkspace.module.css'

export default function WorkloadProjectSettings({
  project,
  onUpdate,
  onRotate,
  onDelete,
}: {
  project: Project
  onUpdate: (project: Project) => void
  onRotate: (project: Project, token: string) => void
  onDelete: () => void
}) {
  const [retention, setRetention] = useState(
    project.retention_days == null ? '' : String(project.retention_days),
  )
  const [confirmedName, setConfirmedName] = useState('')
  const [rotating, setRotating] = useState(false)
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')

  async function perform(operation: () => Promise<void>) {
    if (busy) return
    setBusy(true)
    setStatus('')
    setError('')
    try {
      await operation()
    } catch (cause) {
      setError(String(cause))
    } finally {
      setBusy(false)
    }
  }

  return (
    <details className={css.trace}>
      <summary>Project settings</summary>
      <form
        className={css.form}
        onSubmit={(event) => {
          event.preventDefault()
          void perform(async () => {
            onUpdate(
              await workloadProjectApi.retention(
                project.id,
                retention === '' ? null : Number(retention),
              ),
            )
            setStatus('Trace inbox retention saved.')
          })
        }}
      >
        <label className={css.field}>
          Trace retention in days
          <input
            type="number"
            min={1}
            max={365}
            value={retention}
            onChange={(event) => setRetention(event.target.value)}
          />
        </label>
        <button disabled={busy}>Save retention</button>
      </form>
      <p>
        Leave blank to keep inbox traces indefinitely. Saved datasets and runs remain available
        regardless of inbox retention.
      </p>
      {rotating ? (
        <div className={css.form}>
          <p>
            Rotating the token immediately expires the existing SDK token. Update connected apps
            with the new token.
          </p>
          <button
            disabled={busy}
            onClick={() =>
              void perform(async () => {
                const { ingest_token, ...updated } = await workloadProjectApi.rotate(project.id)
                onRotate(updated, ingest_token)
                setRotating(false)
                setStatus('New token is available under Configure capture.')
              })
            }
          >
            Rotate and show new token
          </button>
          <button disabled={busy} onClick={() => setRotating(false)}>
            Cancel rotation
          </button>
        </div>
      ) : (
        <button disabled={busy} onClick={() => setRotating(true)}>
          Rotate ingest token
        </button>
      )}
      <details className={css.trace}>
        <summary>Delete project</summary>
        <p>
          Deletes this project and all its traces, datasets, comparisons, and reviews. Wait for
          active runs to finish first.
        </p>
        <form
          className={css.form}
          onSubmit={(event) => {
            event.preventDefault()
            if (confirmedName !== project.name) return
            void perform(async () => {
              await workloadProjectApi.remove(project.id, confirmedName)
              onDelete()
            })
          }}
        >
          <label className={css.field}>
            Enter the project name
            <input
              value={confirmedName}
              onChange={(event) => setConfirmedName(event.target.value)}
            />
          </label>
          <button disabled={busy || confirmedName !== project.name}>
            Permanently delete project
          </button>
        </form>
      </details>
      {status && <p role="status">{status}</p>}
      {error && <p role="alert">{error}</p>}
    </details>
  )
}
