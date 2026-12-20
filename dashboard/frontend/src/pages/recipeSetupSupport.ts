import type {
  DecisionReadiness,
  DecisionState,
  ModelFacts,
  PositionReadiness,
  PositionState,
  RecipeSetupView,
  SetupBinding,
  SetupDocument,
  SetupGroup,
  SetupReadiness,
  SetupRecommendation,
  SetupTestResult,
} from '../types/recipeSetup'

export const RECIPE_SETUP_STEPS = [
  'Overview',
  'Connections',
  'Models',
  'Try routing',
  'Activate',
  'Connect your agent',
] as const
export type RecipeSetupStep = 0 | 1 | 2 | 3 | 4 | 5

const ORDINALS = ['first', 'second', 'third', 'fourth', 'fifth']

/** A position's name: "General · first choice", or "Vision · 2" in a pool. */
export function slotLabel(group: Pick<SetupGroup, 'kind' | 'title'>, index: number): string {
  if (group.kind === 'pool') return `${group.title} · ${index + 1}`
  return `${group.title} · ${ORDINALS[index] ?? `#${index + 1}`} choice`
}

/** 1000000 → "1M", 131072 → "128K". */
export function formatTokens(tokens?: number): string {
  if (!tokens) return '—'
  if (tokens >= 1_000_000) return `${Number((tokens / 1_000_000).toFixed(1))}M`
  if (tokens >= 1000)
    return `${Math.round(tokens / 1024) === tokens / 1024 ? tokens / 1024 : Math.round(tokens / 1000)}K`
  return String(tokens)
}

/** A live model's key, `connection/model@api_format`, as `connection/model`. */
export function modelKeyLabel(key: string): string {
  return key.replace(/@[a-z_]+$/, '')
}

export function recommendationLabel(recommendation?: SetupRecommendation): string {
  return (
    recommendation?.display_name ||
    recommendation?.facts?.display_name ||
    recommendation?.model ||
    ''
  )
}

export const API_FORMAT_LABELS: Record<string, string> = {
  chat_completions: 'Chat Completions',
  responses: 'Responses',
  messages: 'Messages',
}

export const DECISION_STATE_LABELS: Record<DecisionState, string> = {
  ready: 'Ready',
  exempt: 'Blocks requests',
  needs_model: 'Needs a model',
  untested: 'Untested',
  failing: 'Test call fails',
  lacks_capability: 'Lacks a capability',
}

export const POSITION_STATE_LABELS: Record<PositionState, string> = {
  unbound: 'Not bound',
  untested: 'Not tested',
  failing: 'Test call fails',
  lacks_capability: 'Lacks a capability',
  live: 'Live',
}

export const MISSING_LABELS: Record<string, string> = {
  tools: 'tool calls',
  image_input: 'image input',
  context_window: 'a known context window',
  api_format: 'a Chat API',
}

export type Tone = 'success' | 'warning' | 'danger' | 'neutral' | 'info'

export function decisionTone(state: DecisionState): Tone {
  if (state === 'ready') return 'success'
  if (state === 'exempt') return 'neutral'
  if (state === 'untested') return 'info'
  if (state === 'needs_model') return 'warning'
  return 'danger'
}

export function positionTone(state: PositionState): Tone {
  if (state === 'live') return 'success'
  if (state === 'unbound') return 'neutral'
  if (state === 'untested') return 'info'
  return 'danger'
}

/** The decisions that take a model from the group, by name. */
export function decisionsUsingGroup(document: SetupDocument, groupId: string): string[] {
  return document.decisions
    .filter((decision) => decision.steps.some((step) => step.group === groupId))
    .map((decision) => decision.name)
}

/** The providers a style's recommendations come from, with how many positions each fills, most first. */
export function styleProviders(
  document: SetupDocument,
): Array<{ provider: string; positions: number }> {
  const counts = new Map<string, number>()
  for (const group of document.groups) {
    for (const position of group.positions) {
      if (position.provider) counts.set(position.provider, (counts.get(position.provider) ?? 0) + 1)
    }
  }
  return [...counts.entries()]
    .map(([provider, positions]) => ({ provider, positions }))
    .sort(
      (left, right) =>
        right.positions - left.positions || left.provider.localeCompare(right.provider),
    )
}

/** The latest test of a bound model, if it was tested. */
export function bindingTest(
  view: Pick<RecipeSetupView, 'tests'>,
  binding?: SetupBinding,
): SetupTestResult | undefined {
  if (!binding) return undefined
  return view.tests.find(
    (test) =>
      test.connection === binding.connection &&
      test.model === binding.model &&
      test.api_format === binding.api_format,
  )
}

export type Fit = 'yes' | 'no' | 'unknown'

/** Whether a model has a capability: what its test call showed, else what its facts declare. */
export function capabilityFit(
  facts: ModelFacts | undefined,
  capability: 'tools' | 'vision',
  probe?: { ok: boolean },
): Fit {
  if (probe) return probe.ok ? 'yes' : 'no'
  const declared =
    facts?.capabilities?.includes(capability) ||
    (capability === 'vision' && facts?.modalities?.input?.includes('image'))
  return declared ? 'yes' : 'unknown'
}

/** The first decision, in the recipe's order, that still keeps activation back. */
export function nextDecisionNeedingModel(
  decisions: DecisionReadiness[],
): DecisionReadiness | undefined {
  return decisions.find((decision) => decision.state !== 'ready' && decision.state !== 'exempt')
}

export interface SkippedPosition {
  slot: string
  label: string
  reason: string
}

/** The positions activation leaves out, and why: unbound, failing, or lacking what the level needs. */
export function skippedPositions(
  view: Pick<RecipeSetupView, 'document' | 'readiness'>,
): SkippedPosition[] {
  const skipped: SkippedPosition[] = []
  for (const groupReadiness of view.readiness.groups) {
    const group = view.document.groups.find((candidate) => candidate.id === groupReadiness.id)
    if (!group) continue
    groupReadiness.positions.forEach((position: PositionReadiness, index: number) => {
      if (position.state === 'live') return
      if (position.state === 'unbound' && !group.positions[index]?.model) return
      skipped.push({
        slot: position.slot,
        label: slotLabel(group, index),
        reason: positionReason(position),
      })
    })
  }
  return skipped
}

export interface SingleModelDecision {
  name: string
  /** The groups its live model comes from, in step order. */
  groups: string[]
}

/** The ready decisions with one live model: a failed call has no other model to fall back to. */
export function singleModelDecisions(
  readiness: Pick<SetupReadiness, 'decisions'>,
): SingleModelDecision[] {
  return readiness.decisions
    .filter((decision) => decision.state === 'ready' && decision.single_model)
    .map((decision) => ({
      name: decision.name,
      groups: [
        ...new Set(
          (decision.steps ?? []).filter((step) => !step.skipped).map((step) => step.group),
        ),
      ],
    }))
}

/** "a, b and c", or "a, b, c and 2 more" past max names. */
export function formatNames(names: string[], max = 4): string {
  if (names.length <= 1) return names.join('')
  if (names.length > max) return `${names.slice(0, max).join(', ')} and ${names.length - max} more`
  return `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`
}

/** Why a position does not serve, said for a person. */
export function positionReason(position: PositionReadiness): string {
  if (position.state === 'unbound') return position.detail || 'not bound'
  if (position.state === 'untested') return 'not tested yet'
  if (position.state === 'failing')
    return position.detail ? `test call failed: ${position.detail}` : 'test call failed'
  if (position.state === 'lacks_capability')
    return `lacks ${(position.missing ?? []).map((item) => MISSING_LABELS[item] ?? item).join(' and ')}`
  return 'live'
}

/** The address clients use: the deployment's public one, else this host at the listener's port. */
export function endpointURL(
  info: { listener_port?: number; public_base_url?: string },
  location?: Pick<Location, 'protocol' | 'hostname'>,
): string {
  if (info.public_base_url) {
    const base = info.public_base_url.replace(/\/+$/, '')
    return base.endsWith('/v1') ? base : `${base}/v1`
  }
  const where = location ?? window.location
  const port = info.listener_port ? `:${info.listener_port}` : ''
  return `${where.protocol}//${where.hostname}${port}/v1`
}
