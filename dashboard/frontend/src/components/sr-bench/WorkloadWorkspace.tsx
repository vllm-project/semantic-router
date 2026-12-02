import { useEffect, useState, type FormEvent } from 'react'
import { workloadApi, type CaptureStatus, type Project } from './workloadApi'
import WorkloadProjectSettings from './WorkloadProjectSettings'
import WorkloadInbox from './WorkloadInbox'
import WorkloadUpload, { type ReviewedUpload } from './WorkloadUpload'
import styles from './WorkloadWorkspace.module.css'
import workload from './WorkloadWorkspace.module.css'

function shellQuote(value: string) {
  return "'" + value.replace(/'/g, "'\\''") + "'"
}

export default function WorkloadWorkspace({ canWrite }: { canWrite: boolean }) {
  const [upload, setUpload] = useState<ReviewedUpload>()
  const [status, setStatus] = useState<CaptureStatus>()
  const [projects, setProjects] = useState<Project[]>([])
  const [selected, setSelected] = useState('')
  const [name, setName] = useState('')
  const [newToken, setNewToken] = useState<{ project: string; value: string }>()
  const [includeContent, setIncludeContent] = useState(false)
  const [error, setError] = useState('')
  const [copyStatus, setCopyStatus] = useState('')
  const [creating, setCreating] = useState(false)
  const [revision, setRevision] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    async function connect() {
      try {
        const next = await workloadApi.status(controller.signal)
        const list = next.enabled ? await workloadApi.projects(controller.signal) : { projects: [] }
        if (controller.signal.aborted) return
        setStatus(next)
        setProjects(list.projects)
        setSelected((current) =>
          list.projects.some((project) => project.id === current)
            ? current
            : (list.projects[0]?.id ?? ''),
        )
      } catch (cause) {
        if (!controller.signal.aborted) setError(String(cause))
      }
    }
    void connect()
    return () => controller.abort()
  }, [revision])

  async function create(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!canWrite || creating || !name.trim()) return
    setCreating(true)
    setError('')
    try {
      const project = await workloadApi.create(name.trim())
      setProjects((current) => [project, ...current])
      setSelected(project.id)
      setNewToken({ project: project.id, value: project.ingest_token })
      setName('')
      setCopyStatus('')
    } catch (cause) {
      setError(String(cause))
    } finally {
      setCreating(false)
    }
  }

  const selectedProject = projects.find((project) => project.id === selected)
  const token = newToken?.project === selected ? newToken.value : undefined
  const variables = `export SR_EVAL_ENDPOINT=${shellQuote(status?.capture_origin ?? '')}\nexport SR_EVAL_TOKEN=${shellQuote(token ?? 'YOUR_PROJECT_TOKEN')}`
  const snippet = `import sr_eval\n\nsr_eval.init(capture_content=${includeContent ? 'True' : 'False'})\nclient = sr_eval.wrap_openai(client)  # Your existing OpenAI client`

  async function copy(value: string) {
    try {
      await navigator.clipboard.writeText(value)
      setCopyStatus('Copied.')
    } catch {
      setCopyStatus('Select and copy the text manually.')
    }
  }

  return (
    <>
      <section className={styles.panel} aria-labelledby="workload-connect">
        <h2 id="workload-connect">Connect your application</h2>
        <p>Capture calls from your existing Python OpenAI client and inspect what arrived.</p>
        {error && (
          <div className={styles.error} role="alert">
            {error}{' '}
            <button
              onClick={() => {
                setError('')
                setRevision((current) => current + 1)
              }}
            >
              Retry connection
            </button>
          </div>
        )}
        {!status && !error && <p role="status">Connecting to the capture service…</p>}
        {status && !status.enabled && (
          <div role="status">
            <p>{status.storage_issue?.error ?? 'Workload storage is unavailable.'}</p>
            {status.storage_issue?.retryable && (
              <button type="button" onClick={() => setRevision((current) => current + 1)}>
                Retry connection
              </button>
            )}
          </div>
        )}
        {status?.enabled && (
          <>
            {projects.length > 0 && (
              <label className={workload.field}>
                Project
                <select
                  aria-label="Project"
                  value={selected}
                  onChange={(event) => {
                    setSelected(event.target.value)
                    setUpload(undefined)
                    setCopyStatus('')
                  }}
                >
                  {projects.map((project) => (
                    <option key={project.id} value={project.id}>
                      {project.name}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {canWrite && (
              <form className={workload.form} onSubmit={create}>
                <label className={workload.field}>
                  New project name
                  <input
                    value={name}
                    onChange={(event) => setName(event.target.value)}
                    maxLength={120}
                    required
                  />
                </label>
                <button className={styles.primary} disabled={creating || !name.trim()}>
                  {creating ? 'Creating…' : 'Create project'}
                </button>
              </form>
            )}
            {!canWrite && projects.length === 0 && (
              <p>Evaluation write access is required to create a project.</p>
            )}
            {selected && (
              <>
                <h3>Install the SDK</h3>
                <pre className={workload.code}>pip install -e ./src/vllm-sr/sdk</pre>
                <p>
                  Run this from the Semantic Router checkout in your application’s Python
                  environment.
                </p>
                <h3>Configure capture</h3>
                <pre className={workload.code}>{variables}</pre>
                <button type="button" onClick={() => void copy(variables)}>
                  Copy environment variables
                </button>
                <p>
                  {token
                    ? 'Save this ingest token now. It is only shown after creation or rotation.'
                    : 'Use your saved ingest token or rotate it in Project settings.'}
                </p>
                <label>
                  <input
                    type="checkbox"
                    checked={includeContent}
                    onChange={(event) => setIncludeContent(event.target.checked)}
                  />{' '}
                  Capture prompts and responses for future replay
                </label>
                {includeContent && (
                  <p>Apply a redaction hook before capturing sensitive content.</p>
                )}
                <pre className={workload.code}>{snippet}</pre>
                <button type="button" onClick={() => void copy(snippet)}>
                  Copy Python setup
                </button>
                {copyStatus && (
                  <span className={workload.copyStatus} role="status">
                    {copyStatus}
                  </span>
                )}
                <p>
                  Make a Chat Completions call. For a short script, call{' '}
                  <code>sr_eval.flush()</code> before exiting.
                </p>
                {canWrite && selectedProject && (
                  <WorkloadProjectSettings
                    key={selectedProject.id}
                    project={selectedProject}
                    onUpdate={(updated) =>
                      setProjects((current) =>
                        current.map((project) => (project.id === updated.id ? updated : project)),
                      )
                    }
                    onRotate={(updated, value) => {
                      setProjects((current) =>
                        current.map((project) => (project.id === updated.id ? updated : project)),
                      )
                      setNewToken({ project: updated.id, value })
                      setCopyStatus('')
                    }}
                    onDelete={() => {
                      setSelected('')
                      setNewToken(undefined)
                      setProjects((current) =>
                        current.filter((project) => project.id !== selectedProject.id),
                      )
                      setRevision((current) => current + 1)
                    }}
                  />
                )}
              </>
            )}
          </>
        )}
      </section>
      {status?.enabled && selected && (
        <>
          <WorkloadInbox key={selected} project={selected} selected={new Set()} disabled={false} />
          {canWrite && (
            <WorkloadUpload
              key={selected}
              project={selected}
              value={upload}
              onChange={setUpload}
              disabled={false}
            />
          )}
        </>
      )}
    </>
  )
}
