import type { PropsWithChildren } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, expect, it, vi } from 'vitest'
import NewEvaluationSheet from './NewEvaluationSheet'
import * as model from './model'

// Render the composer in place instead of mounting its portal.
vi.mock('../../ui/components/overlays', async (original) => ({
  ...(await original<typeof import('../../ui/components/overlays')>()),
  SheetContent: ({ children }: PropsWithChildren) => children,
}))

const router = {
  id: 'router',
  kind: 'mom',
  model: 'recipe',
  base_url: 'http://localhost:8000/v1',
  config_hash: 'fixture-config',
  session_mode: 'session_aware',
} as const
const backend = {
  id: 'backend',
  kind: 'single',
  model: 'direct',
  base_url: 'http://localhost:8001/v1',
  session_mode: 'session_aware',
} as const

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

it.each([
  {
    scenario: 'backend registered first',
    registry: [backend, router],
    expected: [router, backend],
  },
  { scenario: 'backend no longer registered', registry: [router], expected: [router] },
])('keeps the saved cache target order: $scenario', ({ registry, expected }) => {
  vi.stubGlobal('sessionStorage', { getItem: () => null })
  const makeManifest = vi.spyOn(model, 'makeManifest')
  renderToStaticMarkup(
    <NewEvaluationSheet
      open
      ready
      canRun
      mode="live"
      actorID="operator"
      onOpenChange={vi.fn()}
      onStarted={vi.fn()}
      catalog={{ version: 'sr-bench-1.0', profiles: [], benchmarks: [] }}
      datasets={[]}
      targets={registry}
      rerun={{
        name: 'Paired cache re-run',
        profile: 'quick',
        seed: 0,
        benchmarks: ['cache-token-probe-v1'],
        targetIDs: [router.id, backend.id],
        dataset: { path: '/prepared/cache.jsonl', sha256: 'c'.repeat(64) },
        limits: model.DEFAULT_LIMITS,
        sampling: { temperature: 0, max_tokens: 16 },
        outputPolicy: 'bounded',
        costPolicy: 'capability_only',
        matchOptionsFromRun: 'saved-probe',
      }}
    />,
  )
  expect(makeManifest).toHaveReturnedWith(expect.objectContaining({ targets: expected }))
})
