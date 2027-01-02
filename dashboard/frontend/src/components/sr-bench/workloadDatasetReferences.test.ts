import { describe, expect, it } from 'vitest'
import { referencesAfterUploadChange } from './workloadDatasetReferences'
import type { ReviewedUpload } from './WorkloadUpload'

function upload(hash: string): ReviewedUpload {
  return {
    text: '{}',
    preview: {
      preview_sha256: hash,
      counts: { replayable: 1, duplicate: 0, rejected: 0, not_replayable: 0 },
      rows: [],
    },
    selected: new Set(['same-id']),
  }
}

describe('dataset references', () => {
  it('clears an answer when a new upload reuses its event ID', () => {
    const references = new Map([
      ['same-id', 'answer for old prompt'],
      ['captured-id', 'unrelated answer'],
    ])
    const updated = referencesAfterUploadChange(upload('old'), upload('new'), references)
    expect(updated).toEqual(new Map([['captured-id', 'unrelated answer']]))
    expect(references.has('same-id')).toBe(true)
  })

  it('keeps answers when only the selection changes on the same preview', () => {
    const references = new Map([['same-id', 'current answer']])
    expect(referencesAfterUploadChange(upload('same'), upload('same'), references)).toBe(references)
  })
})
