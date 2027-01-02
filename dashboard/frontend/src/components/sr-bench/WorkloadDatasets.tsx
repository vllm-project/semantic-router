import { useState, type FormEvent } from 'react'
import WorkloadComparisons from './WorkloadComparisons'
import WorkloadInbox from './WorkloadInbox'
import WorkloadUpload, { type ReviewedUpload } from './WorkloadUpload'
import WorkloadSavedDatasets from './WorkloadSavedDatasets'
import { referencesAfterUploadChange } from './workloadDatasetReferences'
import { workloadDatasetApi } from './workloadApi'
import styles from './WorkloadWorkspace.module.css'
import workload from './WorkloadWorkspace.module.css'

export default function WorkloadDatasets({
  project,
  canWrite,
  canRun,
  comparisonEnabled,
}: {
  project: string
  canWrite: boolean
  canRun: boolean
  comparisonEnabled: boolean
}) {
  const [selected, setSelected] = useState(new Set<string>())
  const [upload, setUpload] = useState<ReviewedUpload>()
  const [name, setName] = useState('')
  const [split, setSplit] = useState(false)
  const [references, setReferences] = useState(new Map<string, string>())
  const [saving, setSaving] = useState(false)
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  const [revision, setRevision] = useState(0)
  const [uploadRevision, setUploadRevision] = useState(0)
  const [labelFor, setLabelFor] = useState('')
  const ids = [...selected, ...(upload?.selected ?? [])]

  function select(id: string, checked: boolean) {
    setSelected((current) => {
      const next = new Set(current)
      if (checked) next.add(id)
      else next.delete(id)
      return next
    })
  }

  function updateUpload(next?: ReviewedUpload) {
    setReferences((current) => referencesAfterUploadChange(upload, next, current))
    setUpload(next)
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!canWrite || saving || !name.trim() || !ids.length || ids.length > 2000) return
    setSaving(true)
    setError('')
    setNotice('')
    try {
      const saved = await workloadDatasetApi.save(project, {
        name: name.trim(),
        event_ids: [...selected],
        ...(upload?.selected.size
          ? {
              upload: upload.text,
              upload_ids: [...upload.selected],
              preview_sha256: upload.preview.preview_sha256,
            }
          : {}),
        split,
        references: Object.fromEntries(
          ids.flatMap((id) => {
            const answer = references.get(id)?.trim()
            return answer ? [[id, answer]] : []
          }),
        ),
      })
      setNotice(
        `Saved ${saved.name} with ${saved.case_count} replayable ${saved.case_count === 1 ? 'case' : 'cases'}.`,
      )
      setSelected(new Set())
      setUpload(undefined)
      setReferences(new Map())
      setLabelFor('')
      setName('')
      setSplit(false)
      setRevision((current) => current + 1)
      setUploadRevision((current) => current + 1)
    } catch (cause) {
      setError(String(cause))
    } finally {
      setSaving(false)
    }
  }

  return (
    <>
      <WorkloadInbox
        project={project}
        selected={selected}
        onSelect={canWrite ? select : undefined}
        disabled={saving}
      />
      {canWrite && (
        <>
          <WorkloadUpload
            key={uploadRevision}
            project={project}
            value={upload}
            onChange={updateUpload}
            disabled={saving}
          />
          <section className={styles.panel} aria-labelledby="workload-create-dataset">
            <h2 id="workload-create-dataset">Build a dataset</h2>
            <p>
              {selected.size} captured · {upload?.selected.size ?? 0} uploaded · {ids.length}{' '}
              selected
            </p>
            {ids.length === 0 && (
              <p>Select replayable traces from the inbox or preview a JSONL file.</p>
            )}
            {ids.length > 2000 && <p role="alert">Select at most 2,000 cases.</p>}
            <form onSubmit={save}>
              <fieldset disabled={saving} className={workload.datasetFields}>
                <label className={workload.field}>
                  Dataset name
                  <input
                    required
                    maxLength={120}
                    value={name}
                    onChange={(event) => setName(event.target.value)}
                  />
                </label>
                <label>
                  <input
                    type="checkbox"
                    checked={split}
                    onChange={(event) => setSplit(event.target.checked)}
                  />{' '}
                  Create development and holdout splits
                </label>
                {split && (
                  <p>
                    Related calls stay together. About one in five groups is assigned to holdout.
                    Use exploratory mode for small selections that cannot populate both splits.
                  </p>
                )}
                {ids.length > 0 && (
                  <details>
                    <summary>Selected cases and optional reference answers</summary>
                    <label className={workload.field}>
                      Selected case
                      <select
                        aria-label="Selected case"
                        value={ids.includes(labelFor) ? labelFor : ''}
                        onChange={(event) => setLabelFor(event.target.value)}
                      >
                        <option value="">Choose a case</option>
                        {ids.map((id) => (
                          <option value={id} key={id}>
                            {id}
                          </option>
                        ))}
                      </select>
                    </label>
                    {ids.includes(labelFor) && (
                      <>
                        <label className={workload.field}>
                          Expected answer
                          <textarea
                            value={references.get(labelFor) ?? ''}
                            maxLength={4096}
                            onChange={(event) => {
                              const answer = event.target.value
                              setReferences((current) => new Map(current).set(labelFor, answer))
                            }}
                          />
                        </label>
                        <button
                          type="button"
                          onClick={() => {
                            if (selected.has(labelFor)) select(labelFor, false)
                            else if (upload) {
                              const next = new Set(upload.selected)
                              next.delete(labelFor)
                              setUpload({ ...upload, selected: next })
                            }
                            setLabelFor('')
                          }}
                        >
                          Remove selected case
                        </button>
                      </>
                    )}
                  </details>
                )}
                <button
                  className={styles.primary}
                  disabled={!name.trim() || !ids.length || ids.length > 2000}
                >
                  {saving ? 'Saving…' : 'Save dataset'}
                </button>
              </fieldset>
            </form>
            {notice && <p role="status">{notice}</p>}
            {error && <p role="alert">{error}</p>}
          </section>
        </>
      )}
      <WorkloadSavedDatasets project={project} revision={revision} />
      {comparisonEnabled && (
        <WorkloadComparisons
          project={project}
          revision={revision}
          canRun={canRun}
          canWrite={canWrite}
        />
      )}
    </>
  )
}
