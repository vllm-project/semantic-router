import modelCatalogMetadata from '../modelCatalogMetadata'
import type { BuiltInModelMetadata } from '../types/modelCatalog'
import type {
  DecisionReadiness,
  DecisionState,
  ModelFacts,
  PositionReadiness,
  PositionState,
  RecipeSetupView,
  RoutingSignal,
  SetupBinding,
  SetupConnection,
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
  not_on_source: 'Model not on its source',
}

export const POSITION_STATE_LABELS: Record<PositionState, string> = {
  unbound: 'Not bound',
  untested: 'Not tested',
  failing: 'Test call fails',
  lacks_capability: 'Lacks a capability',
  not_on_source: 'Not on this source',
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

/**
 * A routing preview's matched signals as readings: the decision model's (systemone) first, named
 * without their type, then the recipe's other signals as type: name. A confidence shows only where
 * the signal reported one.
 */
export function routingReadings(
  signals: RoutingSignal[],
): Array<{ label: string; confidence?: number; model: boolean }> {
  return [...signals]
    .sort((left, right) => Number(right.type === 'systemone') - Number(left.type === 'systemone'))
    .map((signal) => ({
      label: signal.type === 'systemone' ? signal.name : `${signal.type}: ${signal.name}`,
      confidence:
        signal.confidenceAvailable !== false && signal.confidence > 0
          ? signal.confidence
          : undefined,
      model: signal.type === 'systemone',
    }))
}

export interface ModelVendor {
  /** A bundled logo key (modelProviderIconAssets), else the model id's namespace. */
  logo: string
  name: string
}

type VendorCard = Pick<BuiltInModelMetadata, 'id' | 'publisher' | 'presentation'>

/** Who publishes a recommended model, from its catalog card: "Alibaba" for "Alibaba / Qwen". */
export function modelVendor(
  model: string,
  cards: readonly VendorCard[] = modelCatalogMetadata.models,
): ModelVendor {
  const card = cards.find((candidate) => candidate.id === model)
  const namespace = model.split('/')[0]
  const logo = card?.presentation.logo.startsWith('package:')
    ? card.presentation.logo.slice('package:'.length)
    : namespace
  return { logo, name: card?.publisher.split(' / ')[0] ?? namespace }
}

/** The vendors of the models a style recommends, once each, in level order. */
export function recommendedVendors(
  document: Pick<SetupDocument, 'groups'>,
  cards: readonly VendorCard[] = modelCatalogMetadata.models,
): ModelVendor[] {
  const vendors = new Map<string, ModelVendor>()
  for (const group of document.groups) {
    for (const position of group.positions) {
      if (!position.model) continue
      const vendor = modelVendor(position.model, cards)
      if (!vendors.has(vendor.name)) vendors.set(vendor.name, vendor)
    }
  }
  return [...vendors.values()]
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

/**
 * The ready decisions that move along the ladder with one live model on every rung: there is
 * nowhere to move, so activation has them keep that model.
 */
export function stillMovingDecisions(
  view: Pick<RecipeSetupView, 'document'> & { readiness: Pick<SetupReadiness, 'decisions'> },
): string[] {
  const moving = new Set(
    view.document.decisions
      .filter((decision) => decision.kind === 'moves')
      .map((decision) => decision.name),
  )
  return singleModelDecisions(view.readiness)
    .map((decision) => decision.name)
    .filter((name) => moving.has(name))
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
  if (position.state === 'not_on_source') return position.detail || 'its source does not list it'
  if (position.state === 'failing')
    return position.detail ? `test call failed: ${position.detail}` : 'test call failed'
  if (position.state === 'lacks_capability')
    return `lacks ${(position.missing ?? []).map((item) => MISSING_LABELS[item] ?? item).join(' and ')}`
  return 'live'
}

export interface ReplacementSlot {
  slot: string
  group: SetupGroup
  index: number
  label: string
  reason: string
}

/**
 * The positions to replace, in the recipe's order: a bound model its source doesn't list, and an
 * unbound recommendation no connection lists.
 */
export function replacementSlots(
  view: Pick<RecipeSetupView, 'document' | 'readiness' | 'recommendations' | 'connections'>,
): ReplacementSlot[] {
  const slots: ReplacementSlot[] = []
  for (const group of view.document.groups) {
    const readiness = view.readiness.groups.find((candidate) => candidate.id === group.id)
    group.positions.forEach((recommendation, index) => {
      const position = readiness?.positions[index]
      const slot = position?.slot ?? `${group.id}.${index}`
      const label = slotLabel(group, index)
      if (position?.state === 'not_on_source') {
        slots.push({ slot, group, index, label, reason: positionReason(position) })
        return
      }
      if (
        position?.state === 'unbound' &&
        recommendation.model &&
        view.recommendations?.[slot]?.listing === 'not_listed'
      ) {
        slots.push({
          slot,
          group,
          index,
          label,
          reason: `${recommendationLabel(recommendation)} is ${notOnSourcesLabel(view.connections, { lowercase: true })}`,
        })
      }
    })
  }
  return slots
}

const NEEDS_A_MODEL: PositionState[] = ['not_on_source', 'failing', 'lacks_capability']

/**
 * The slots that still need a model, in the recipe's order: an unbound recommendation, and a bound
 * model that isn't live because its source doesn't list it, its test failed or it lacks what the
 * level needs. An optional position, with no recommendation, needs none.
 */
export function slotsNeedingModel(
  view: Pick<RecipeSetupView, 'document' | 'readiness'>,
  groupId?: string,
): string[] {
  const slots: string[] = []
  for (const group of view.document.groups) {
    if (groupId && group.id !== groupId) continue
    const readiness = view.readiness.groups.find((candidate) => candidate.id === group.id)
    group.positions.forEach((recommendation, index) => {
      const position = readiness?.positions[index]
      const state = position?.state ?? 'unbound'
      if ((state === 'unbound' && recommendation.model) || NEEDS_A_MODEL.includes(state))
        slots.push(position?.slot ?? `${group.id}.${index}`)
    })
  }
  return slots
}

/** "General · first choice" for a slot id such as general.0. */
export function slotName(document: Pick<SetupDocument, 'groups'>, slot: string): string {
  const [groupId, index] = slot.split('.')
  const group = document.groups.find((candidate) => candidate.id === groupId)
  return group ? slotLabel(group, Number(index ?? 0)) : slot
}

export interface BatchFacts {
  contextWindow?: number
  tools: boolean
  vision: boolean
}

/** For each slot whose level needs more than the model's facts declare, what it lacks. */
export function batchFitIssues(
  document: Pick<SetupDocument, 'groups'>,
  slots: string[],
  facts: BatchFacts,
): Array<{ slot: string; missing: string[] }> {
  const issues: Array<{ slot: string; missing: string[] }> = []
  for (const slot of slots) {
    const needs = document.groups.find((group) => group.id === slot.split('.')[0])?.needs ?? {}
    const missing = [
      ...(needs.tools && !facts.tools ? ['tool calls'] : []),
      ...(needs.image_input && !facts.vision ? ['image input'] : []),
      ...(needs.context_window && (facts.contextWindow ?? 0) < needs.context_window
        ? [`context ≥ ${formatTokens(needs.context_window)}`]
        : []),
    ]
    if (missing.length) issues.push({ slot, missing })
  }
  return issues
}

/** Where a batch of slots stands after its bind and test: live, still to test, or why not live. */
export function batchOutcome(
  view: Pick<RecipeSetupView, 'readiness'>,
  slots: string[],
): { live: string[]; pending: string[]; failed: Array<{ slot: string; reason: string }> } {
  const positions = view.readiness.groups.flatMap((group) => group.positions)
  const outcome = {
    live: [] as string[],
    pending: [] as string[],
    failed: [] as Array<{ slot: string; reason: string }>,
  }
  for (const slot of slots) {
    const position = positions.find((candidate) => candidate.slot === slot)
    if (position?.state === 'live') outcome.live.push(slot)
    else if (!position || position.state === 'untested' || position.state === 'unbound')
      outcome.pending.push(slot)
    else outcome.failed.push({ slot, reason: positionReason(position) })
  }
  return outcome
}

/** "Not on Lab gateway" for one source, "Not on your sources" for several; lowercase starts with "not". */
export function notOnSourcesLabel(
  connections: Array<{ name: string }>,
  { lowercase = false }: { lowercase?: boolean } = {},
): string {
  const where = connections.length === 1 ? connections[0].name : 'your sources'
  return `${lowercase ? 'not' : 'Not'} on ${where}`
}

/** How many of the recommended models a listing source serves, counting each model once. */
export function recommendedCoverage(
  document: SetupDocument,
  connection: Pick<SetupConnection, 'not_listed'>,
): { served: number; total: number } {
  const total = new Set(
    document.groups.flatMap((group) =>
      group.positions.map((position) => position.model).filter(Boolean),
    ),
  ).size
  return { served: Math.max(0, total - (connection.not_listed?.length ?? 0)), total }
}

/** The listed models that match a query, case-insensitively, in list order. */
export function filterModels(models: string[], query: string): string[] {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean)
  if (!words.length) return models
  return models.filter((model) => words.every((word) => model.toLowerCase().includes(word)))
}

export interface StepProgress {
  finished: boolean
  /** The furthest step the user reached. */
  furthest: number
  connections: number
  canActivate: boolean
}

/**
 * Which steps are complete: each one the user went past whose work is done (a source for
 * Connections, every decision ready for Models), all of them once the recipe is active.
 */
export function completedSteps(progress: StepProgress): boolean[] {
  return RECIPE_SETUP_STEPS.map((_, index) => {
    if (progress.finished) return index < RECIPE_SETUP_STEPS.length - 1
    if (index === 1) return progress.connections > 0 && progress.furthest > 1
    if (index === 2) return progress.canActivate
    if (index === 4) return false
    return index < progress.furthest
  })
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
