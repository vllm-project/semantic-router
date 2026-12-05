import { describe, expect, it } from 'vitest'
import { rerunSource } from './rerunSource'
import type { Manifest, Run } from './types'

const manifest = {
  version: 'sr-bench-1.0',
  name: 'Session dry run',
  mode: 'preview',
  profile: 'quick',
  seed: 42,
  targets: [{ id: 'balance', kind: 'mom', model: 'MoM', base_url: 'http://localhost:8000/v1' }],
  limits: {},
  sampling: { temperature: 0, seed: 42 },
  dataset: { path: '/prepared/quick.jsonl', sha256: 'a'.repeat(64), benchmarks: ['mmlu-pro'] },
} as unknown as Manifest

const savedRun = (overrides: Partial<Manifest> = {}): Run =>
  ({
    id: 'run-1',
    status: 'completed',
    created_at: '2026-09-18T00:00:00Z',
    manifest: { ...manifest, ...overrides },
  }) as unknown as Run

describe('rerunSource', () => {
  it('carries the saved routing preview context into the re-run', () => {
    const context = {
      session_id: 'session-alpha',
      conversation_id: 'conversation-beta',
      sampling_seed: 73,
    }
    const source = rerunSource(savedRun({ preview_context: context }))
    expect(source.previewContext).toEqual(context)
    expect(source.sampling.seed).toBe(42)
    // The composer edits its own copy, never the saved run.
    expect(source.previewContext).not.toBe(context)
  })

  it('leaves the preview context empty when the run saved none', () => {
    expect(rerunSource(savedRun()).previewContext).toBeUndefined()
  })
})
