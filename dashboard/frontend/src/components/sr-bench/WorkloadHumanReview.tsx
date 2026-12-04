import { useEffect, useState } from 'react'
import { workloadAnalysisApi, type WorkloadOverview } from './workloadAnalysisApi'
import { percent } from './workloadMetricFormat'
import css from './WorkloadWorkspace.module.css'

export default function WorkloadHumanReview({
  project,
  run,
  review,
  canWrite,
  onSave,
}: {
  project: string
  run: string
  review: NonNullable<WorkloadOverview['human_review']>
  canWrite: boolean
  onSave: () => void
}) {
  const [opened, setOpened] = useState(false)
  const [sample, setSample] = useState<{ messages: unknown; answer_a: string; answer_b: string }>()
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const ordinal = review.next_ordinal

  useEffect(() => {
    if (!opened || ordinal === null) return
    const controller = new AbortController()
    workloadAnalysisApi
      .review(project, run, ordinal, controller.signal)
      .then((value) => {
        if (!controller.signal.aborted) setSample(value)
      })
      .catch((cause) => {
        if (!controller.signal.aborted) setError(String(cause))
      })
    return () => controller.abort()
  }, [opened, ordinal, project, run])

  async function vote(choice: 'A' | 'B' | 'tie') {
    if (!canWrite || ordinal === null || saving) return
    setSaving(true)
    setError('')
    try {
      await workloadAnalysisApi.vote(project, run, ordinal, choice)
      setSample(undefined)
      setOpened(false)
      onSave()
    } catch (cause) {
      setError(String(cause))
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className={css.trace}>
      <h4>Blinded human review</h4>
      <p>
        {review.reviewed}/{review.sample_size} sampled pairs reviewed · Agreement{' '}
        {percent(review.agreement)}
      </p>
      <p>
        {review.supported
          ? 'The judge met the local agreement criterion for this run.'
          : `Adoption requires at least ${review.required} reviewed pairs and 80% agreement with the judge. This check applies to this run.`}
      </p>
      {error && <p role="alert">{error}</p>}
      {canWrite && ordinal !== null && !opened && (
        <button onClick={() => setOpened(true)}>Review next blinded pair</button>
      )}
      {opened && !sample && !error && <p role="status">Loading blinded pair…</p>}
      {opened && (
        <button
          disabled={saving}
          onClick={() => {
            setOpened(false)
            setSample(undefined)
            setError('')
          }}
        >
          Close review
        </button>
      )}
      {sample && (
        <>
          <details>
            <summary>Request messages</summary>
            <pre className={css.code}>{JSON.stringify(sample.messages, null, 2)}</pre>
          </details>
          <div className={css.comparisonGrid}>
            <div className={css.answer}>
              <h4>Answer A</h4>
              <div className={css.answerText}>{sample.answer_a}</div>
            </div>
            <div className={css.answer}>
              <h4>Answer B</h4>
              <div className={css.answerText}>{sample.answer_b}</div>
            </div>
          </div>
          <div className={css.form}>
            <button disabled={saving} onClick={() => void vote('A')}>
              Prefer A
            </button>
            <button disabled={saving} onClick={() => void vote('B')}>
              Prefer B
            </button>
            <button disabled={saving} onClick={() => void vote('tie')}>
              Tie
            </button>
          </div>
        </>
      )}
    </div>
  )
}
