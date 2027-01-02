import { useEffect, useState } from 'react'
import { workloadApi, type Trace } from './workloadApi'
import styles from './WorkloadWorkspace.module.css'
import workload from './WorkloadWorkspace.module.css'

export default function WorkloadInbox({
  project,
  selected,
  onSelect,
  disabled,
}: {
  project: string
  selected: Set<string>
  onSelect?: (id: string, checked: boolean) => void
  disabled: boolean
}) {
  const [search, setSearch] = useState('')
  const [replayable, setReplayable] = useState(false)
  const [rows, setRows] = useState<Trace[]>()
  const [error, setError] = useState('')
  const [before, setBefore] = useState<number>()
  const [next, setNext] = useState<number | null>(null)
  const [revision, setRevision] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function read() {
      try {
        const result = await workloadApi.traces(
          project,
          controller.signal,
          before,
          search,
          replayable,
        )
        if (controller.signal.aborted) return
        setRows(result.traces)
        setNext(result.next_cursor)
        setError('')
      } catch (cause) {
        if (!controller.signal.aborted) setError(String(cause))
      } finally {
        if (!controller.signal.aborted && before === undefined) {
          timer = setTimeout(() => void read(), 4000)
        }
      }
    }
    void read()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [project, before, revision, search, replayable])

  function showPage(cursor?: number) {
    setRows(undefined)
    setBefore(cursor)
    setNext(null)
    setRevision((current) => current + 1)
  }

  return (
    <section className={styles.panel} aria-labelledby="workload-inbox">
      <div className={styles.sectionHeading}>
        <h2 id="workload-inbox">Trace inbox</h2>
        <button onClick={() => showPage()}>Refresh latest traces</button>
      </div>
      <div className={workload.form}>
        <label className={workload.field}>
          Search model or event ID
          <input
            value={search}
            maxLength={128}
            onChange={(event) => {
              setSearch(event.target.value)
              showPage()
            }}
          />
        </label>
        <label>
          <input
            type="checkbox"
            checked={replayable}
            onChange={(event) => {
              setReplayable(event.target.checked)
              showPage()
            }}
          />{' '}
          Replayable only
        </label>
        {onSelect && (
          <button
            disabled={
              disabled || !rows?.some((trace) => trace.replayable && !selected.has(trace.event_id))
            }
            onClick={() =>
              rows?.forEach((trace) => {
                if (trace.replayable) onSelect(trace.event_id, true)
              })
            }
          >
            Select replayable on this page
          </button>
        )}
      </div>
      {error && <p role="alert">{error}</p>}
      {!rows && !error && <p role="status">Loading traces…</p>}
      {rows?.length === 0 &&
        (search || replayable ? (
          <p>No traces match these filters.</p>
        ) : (
          <p role="status">
            Waiting for the first trace. Make a call with your wrapped client and check{' '}
            <code>sr_eval.status()</code> if it does not appear.
          </p>
        ))}
      {rows?.map((trace) => (
        <div key={trace.seq} className={workload.trace}>
          {onSelect && (
            <label>
              <input
                type="checkbox"
                checked={selected.has(trace.event_id)}
                disabled={disabled || !trace.replayable}
                onChange={(event) => onSelect(trace.event_id, event.target.checked)}
              />{' '}
              Select <code>{trace.event_id}</code>
            </label>
          )}
          <details>
            <summary>
              {trace.payload.model} · {trace.payload.status} ·{' '}
              {new Date(trace.received_at).toLocaleString()}
              {trace.payload.duration_ms != null &&
                ` · ${Math.round(trace.payload.duration_ms)} ms`}
              {' · '}
              {trace.replayable
                ? 'Replayable'
                : trace.payload.capture_content
                  ? 'Cannot replay'
                  : 'Metadata only'}
            </summary>
            {!trace.replayable && (
              <p>{trace.reasons.map((reason) => reason.replace(/_/g, ' ')).join(', ')}</p>
            )}
            <p>
              Event ID <code>{trace.event_id}</code>
            </p>
            {trace.payload.capture_content && (
              <pre className={workload.code}>
                {JSON.stringify(
                  { request: trace.payload.request, response: trace.payload.response },
                  null,
                  2,
                )}
              </pre>
            )}
          </details>
        </div>
      ))}
      {next !== null && <button onClick={() => showPage(next)}>Older traces</button>}
    </section>
  )
}
