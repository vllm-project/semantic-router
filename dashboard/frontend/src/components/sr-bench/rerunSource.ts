import { DEFAULT_LIMITS } from './model'
import type { Manifest, Run } from './types'

/** Settings carried over from a saved run when it is evaluated again. */
export interface RerunSource {
  name: string
  profile: string
  seed: number
  benchmarks: string[]
  targetIDs: string[]
  limits: Manifest['limits']
  sampling: Manifest['sampling']
  matchOptionsFromRun?: string
  previewContext?: NonNullable<Manifest['preview_context']>
  outputPolicy: 'bounded' | 'native'
  costPolicy: 'require_priced' | 'capability_only'
  dataset?: { path: string; sha256: string }
}

export function rerunSource(run: Run): RerunSource {
  const manifest = run.manifest
  const dataset = manifest.dataset
  const cacheProbe = 'cache-token-probe-v1'
  const hasCacheProbe =
    manifest.adapter_versions?.[cacheProbe] !== undefined || dataset?.benchmarks?.includes(cacheProbe)
  return {
    name: `${manifest.name} · re-run`,
    profile: manifest.profile,
    seed: manifest.seed,
    benchmarks: dataset?.benchmarks ?? [],
    targetIDs: manifest.targets.map((target) => target.id),
    limits: { ...DEFAULT_LIMITS, ...manifest.limits },
    sampling: { ...manifest.sampling },
    ...(manifest.mode === 'live' && hasCacheProbe ? { matchOptionsFromRun: run.id } : {}),
    ...(manifest.mode === 'preview' && manifest.preview_context
      ? { previewContext: savedPreviewContext(manifest.preview_context) }
      : {}),
    outputPolicy: manifest.output_policy === 'native' ? 'native' : 'bounded',
    costPolicy: manifest.cost_policy === 'capability_only' ? 'capability_only' : 'require_priced',
    ...(dataset?.path && dataset.sha256
      ? { dataset: { path: dataset.path, sha256: dataset.sha256 } }
      : {}),
  }
}

type PreviewContext = NonNullable<Manifest['preview_context']>

/** Copy only the well-typed fields, since older saved runs may hold other values. */
function savedPreviewContext(context: PreviewContext): PreviewContext {
  const { session_id, conversation_id, sampling_seed } = context as Record<string, unknown>
  return {
    ...(typeof session_id === 'string' ? { session_id } : {}),
    ...(typeof conversation_id === 'string' ? { conversation_id } : {}),
    ...(typeof sampling_seed === 'number' ? { sampling_seed } : {}),
  }
}
