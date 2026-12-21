// The session replay's model: each request of a session as the eight stages
// the Router took it through, read from the record's labels and numbers only.
// A stage the record has no field for reads "not recorded"; one the Router
// passed over reads "skipped". Nothing here is estimated except where a stage
// says its timing is nominal.

import type { ProviderCacheAccounting } from './insightsPageTypes'
import type { RunCall } from './insightsRunTypes'
import { isDerivedSession } from './insightsSessionTree'
import { systemOneAnswers } from './insightsSystemOneAnswers'
import type {
  ReplayFallbackExecution,
  ReplayFreshGate,
  ReplayPolicyEvidence,
  ReplayPolicyStep,
  ReplayPolicyTrace,
  ReplayRecord,
  ReplayStageTimings,
  ReplayUtilityTerms,
} from './insightsSessionReplayTypes'

export const STAGE_IDS = [
  'memory',
  'signals',
  'decision',
  'policy',
  'selection',
  'upstream',
  'response',
  'update',
] as const

export type StageId = (typeof STAGE_IDS)[number]

export const STAGE_TITLES: Record<StageId, string> = {
  memory: 'Session & memory',
  signals: 'Signals',
  decision: 'Decision',
  policy: 'Session policy',
  selection: 'Selection',
  upstream: 'Upstream call',
  response: 'Response',
  update: 'Memory update',
}

/** Each stage's entry in route_diagnostics.stage_timings; the response is the upstream call's tail. */
const TIMING_KEYS: Record<StageId, keyof ReplayStageTimings | null> = {
  memory: 'memory_load',
  signals: 'signals',
  decision: 'decision',
  policy: 'session_policy',
  selection: 'selection',
  upstream: 'upstream',
  response: null,
  update: 'memory_update',
}

/** ran: the stage did its work; skipped: the Router passed over it; unrecorded: the record has no field for it; hidden: redacted for this viewer. */
export type StageState = 'ran' | 'skipped' | 'unrecorded' | 'hidden'
export type StageTone = 'neutral' | 'positive' | 'warning' | 'negative' | 'accent'

export interface ReplayFact {
  label: string
  value: string
  mono?: boolean
}

export type RequestKind = 'instruction' | 'tool' | 'side'

export interface IdentityDetail {
  /** harness: the id a header or the body named; router-keyed: the Router's key from how the conversation starts; synthesized: protection's identity.synthesize. */
  source: 'harness' | 'router-keyed' | 'synthesized' | 'unknown'
  header?: string
  conversation?: string
}

export interface MemoryDetail {
  identity: IdentityDetail
  /** How the read of the session's routing memory went: hit, miss or error. */
  read?: string
  phase?: string
  toolLoop: boolean
  memoryTurns?: number
  switches?: number
  idleSeconds?: number
  held?: ReplayPolicyStep
  instruction?: number
  backend?: string
  status?: string
}

export type QuestionState = 'answered' | 'timeout' | 'failed' | 'skipped'

export interface QuestionDetail {
  rule: string
  state: QuestionState
  options: { key: string; p: number }[]
  top?: { key: string; p: number }
  /** The error code the Router recorded, such as systemone_timeout. */
  error?: string
  /** Why a question was not asked, once the Router records it. */
  reason?: string
}

export interface SignalsDetail {
  questions: QuestionDetail[]
  keywords: string[]
  families: { family: string; values: string[] }[]
  errors: { name: string; error: string }[]
  evidence?: ReplayPolicyEvidence
  fallbackCause?: string
}

export interface DecisionDetail {
  name?: string
  recipe?: string
  tier?: number
  priority?: number
  confidence?: number
  strategy?: string
  decidedBy?: string
  candidates?: number
  runnerUp?: string
  held: boolean
}

export interface PolicyAction {
  action: string
  step?: ReplayPolicyStep
  terms: ReplayUtilityTerms
}

export interface PolicyDetail {
  mode?: string
  applied?: boolean
  applyReason?: string
  chosen?: string
  runnerUp?: string
  margin?: number
  rule?: string
  valueUsd?: number
  calibration?: string
  held?: ReplayPolicyStep
  actions: PolicyAction[]
  gate?: ReplayFreshGate
  protection: { action?: string; reason?: string; hardLock?: string }
}

export interface SelectionDetail {
  method?: string
  model?: string
  effort?: string
  effortSource?: string
  ladderMove?: string
  previous?: string
  proposal?: string
  candidates: string[]
  switched: boolean
  moved?: { vendor: string; from: string; to: string }
}

export interface UpstreamAttempt {
  ordinal: number
  model: string
  /** The same model again through the same publisher, after a failure before any answer byte. */
  retry?: boolean
  backend?: string
  publisher?: string
  status: number
  trigger?: string
  retryable?: boolean
  ms?: number
  served: boolean
}

export interface UpstreamDetail {
  attempts: UpstreamAttempt[]
  finalStatus?: string
  status?: number
  lifecycle?: string
  terminal?: string
  ms?: number
  /** From the dispatch to the first response's headers, and on a stream to its first token. */
  ttfbMs?: number
  ttftMs?: number
  /** The failover anchor: the step a fallback-served turn keeps for the next instruction. */
  anchor?: ReplayPolicyStep
  servedByFallback?: string
  retrySameModel: boolean
  streaming: boolean
  fromCache: boolean
  avoided: { vendor: string; until: number; status?: number }[]
  reordered: boolean
}

export interface ResponseDetail {
  prompt?: number
  completion?: number
  cacheRead?: number
  cacheWrite?: number
  cost?: number
  currency?: string
  pricing?: string
  cacheSavings?: number
  providerCache?: ProviderCacheAccounting
  routerCalls: { kind: string; model?: string; calls: number; cost?: number; currency?: string }[]
}

export interface WarmModel {
  model: string
  ageSeconds: number
}

export interface UpdateDetail {
  kind: RequestKind
  /** How the write went: stored, newer_kept (another Router stored a later instruction) or error. */
  write?: string
  anchor?: ReplayPolicyStep
  instruction?: number
  segment?: number
  segmentMove?: 'opened' | 'continued' | 'returned'
  openerResolved?: boolean
  served?: ReplayPolicyStep
  failedOver: boolean
  pWarm?: number
  /** Models the session's earlier records were served by within the prompt cache's TTL, newest first. */
  warm: WarmModel[]
}

export interface StageDetails {
  memory: MemoryDetail
  signals: SignalsDetail
  decision: DecisionDetail
  policy: PolicyDetail
  selection: SelectionDetail
  upstream: UpstreamDetail
  response: ResponseDetail
  update: UpdateDetail
}

/**
 * What a stage's time measures: the stage itself (stage_timings), its signal
 * call, its fallback attempts, or the whole request end to end, the only time
 * today's records hold for the upstream call.
 */
export type StageClock = 'stage' | 'first_byte' | 'receiving' | 'attempts' | 'end_to_end'

export interface ReplayStage<K extends StageId = StageId> {
  id: K
  state: StageState
  tone: StageTone
  /** One line under the node's title. */
  headline: string
  /** Why a stage is skipped, not recorded or hidden. */
  why?: string
  /** The stage's recorded time, in ms, and what it measures. */
  ms?: number
  clock?: StageClock
  /** When the stage started, in ms from the record's timestamp, once the Router records stage times. */
  startMs?: number
  /** nominal: the record holds no time for the stage, and the replay paces it evenly. */
  timing: 'recorded' | 'nominal'
  facts: ReplayFact[]
  detail: StageDetails[K]
}

export type ReplayStages = { [K in StageId]: ReplayStage<K> }

/** One request of the session's replay, from its call in the run. */
export interface ReplayRequest {
  recordId: string
  index: number
  call: RunCall
  kind: RequestKind
  at: number
}

/** What a request's stages read from the session's records before it. */
export interface StageContext {
  sessionId: string
  kind: RequestKind
  at: number
  /** The segment the last earlier instruction was recorded in, and every segment recorded before. */
  previousSegment?: number
  seenSegments: ReadonlySet<number>
  /** The earlier records within the prompt cache's TTL. */
  recent: ReplayRecord[]
}

/** How long a prompt cache stays warm by default (the routing memory's own assumption). */
export const CACHE_TTL_SECONDS = 300

const SIDE_CLASSES = new Set(['compaction', 'auxiliary', 'workflow', 'recovery'])

/** A call's kind: an instruction a person or agent gave, a turn of its tool loop, or a harness's side call. */
export function requestKindOf(
  call: Pick<RunCall, 'markers' | 'request_class' | 'request_kind'>,
): RequestKind {
  if (SIDE_CLASSES.has(call.request_class ?? '') || call.request_kind === 'session_title')
    return 'side'
  if (call.markers?.includes('tool_loop')) return 'tool'
  return 'instruction'
}

const words = (value: string) => value.replace(/[_-]+/g, ' ')
const percent = (p: number) => `${Math.round(p * 100)}%`
const num = (value: number, digits = 4) =>
  Number.isInteger(value)
    ? String(value)
    : value.toFixed(digits).replace(/0+$/, '').replace(/\.$/, '')

interface StageTime {
  startMs: number
  ms: number
  clock: StageClock
}

/**
 * A stage's recorded time. The upstream call splits at its first byte: the
 * upstream stage waits for it, and the response stage receives the rest.
 */
export function timingOf(record: ReplayRecord | undefined, id: StageId): StageTime | undefined {
  const timings = record?.route_diagnostics?.stage_timings
  if (!timings) return undefined
  const upstream = timings.upstream
  const firstByte = upstream?.first_byte_ms
  if (upstream && firstByte !== undefined && firstByte >= upstream.start_ms) {
    const end = upstream.start_ms + upstream.duration_ms
    if (id === 'upstream')
      return { startMs: upstream.start_ms, ms: firstByte - upstream.start_ms, clock: 'first_byte' }
    if (id === 'response')
      return { startMs: firstByte, ms: Math.max(0, end - firstByte), clock: 'receiving' }
  }
  const key = TIMING_KEYS[id]
  const timing = key ? timings[key] : undefined
  return timing ? { startMs: timing.start_ms, ms: timing.duration_ms, clock: 'stage' } : undefined
}

function stage<K extends StageId>(
  id: K,
  record: ReplayRecord | undefined,
  fields: Omit<ReplayStage<K>, 'id' | 'timing'>,
): ReplayStage<K> {
  const timing = timingOf(record, id)
  if (timing) {
    return {
      id,
      ...fields,
      ms: timing.ms,
      clock: timing.clock,
      startMs: timing.startMs,
      timing: 'recorded',
    }
  }
  if (fields.ms !== undefined && Number.isFinite(fields.ms)) {
    return { id, ...fields, clock: fields.clock ?? 'stage', timing: 'recorded' }
  }
  return { id, ...fields, ms: undefined, clock: undefined, timing: 'nominal' }
}

/**
 * Whether the dashboard redacted the record's session policy for this viewer:
 * it empties the object for roles that may not view routing flow details,
 * while the Router omits an empty one.
 */
function policyHidden(record: ReplayRecord): boolean {
  return record.session_policy !== undefined && Object.keys(record.session_policy).length === 0
}

function utilityOf(record: ReplayRecord | undefined): ReplayPolicyTrace | undefined {
  return record?.session_policy?.utility
}

function isHeldToolTurn(record: ReplayRecord): boolean {
  return (
    record.selection_method === 'hold_decision' ||
    record.route_diagnostics?.session_action === 'hard_lock'
  )
}

// ---------------------------------------------------------------- memory

export function identityOf(record: ReplayRecord | undefined, sessionId: string): IdentityDetail {
  const identity = record?.session_policy?.identity
  const header = identity?.headers?.session || undefined
  // a header source with no header name means no conversation header was configured
  const source = identity?.conversation?.source
  const conversation = source && source !== 'header:' ? source : undefined
  if (identity?.identity_source === 'synthesized' || identity?.session?.source === 'synthesized') {
    return { source: 'synthesized', header, conversation }
  }
  if (isDerivedSession(sessionId)) return { source: 'router-keyed', header, conversation }
  if (sessionId) return { source: 'harness', header, conversation }
  return { source: 'unknown', header, conversation }
}

const IDENTITY_TEXT: Record<IdentityDetail['source'], string> = {
  harness: 'harness session id',
  'router-keyed': 'router-keyed from the conversation start',
  synthesized: 'synthesized identity',
  unknown: 'unknown',
}

function memoryStage(
  record: ReplayRecord | undefined,
  sessionId: string,
  kind: RequestKind,
): ReplayStage<'memory'> {
  const identity = identityOf(record, sessionId)
  const policy = record?.session_policy
  const protection = record?.learning?.protection as
    | (Record<string, unknown> & { phase?: string })
    | undefined
  const utility = utilityOf(record)
  const diagnostics = record?.route_diagnostics
  const phase = policy?.phase ?? protection?.phase ?? diagnostics?.session_phase
  const detail: MemoryDetail = {
    identity,
    read: record?.route_diagnostics?.stage_timings?.memory_load?.outcome,
    phase,
    toolLoop: Boolean(policy?.active_tool_loop) || phase === 'tool_loop' || kind === 'tool',
    memoryTurns: policy?.memory_turn_count ?? (protection?.memory_turn_count as number | undefined),
    switches: policy?.switch_count ?? (protection?.switch_count as number | undefined),
    idleSeconds: policy?.idle_known ? policy.idle_for_seconds : undefined,
    held: utility?.held?.model ? utility.held : undefined,
    instruction: utility?.instr,
    backend: diagnostics?.memory_backend,
    status: diagnostics?.memory_status,
  }
  if (!record) {
    return stage('memory', record, {
      state: 'unrecorded',
      tone: 'neutral',
      headline: 'loading…',
      facts: [],
      detail,
    })
  }
  if (policyHidden(record)) {
    return stage('memory', record, {
      state: 'hidden',
      tone: 'neutral',
      headline: 'hidden for your role',
      why: 'Session memory details are shown to roles that can view routing flow details.',
      facts: [],
      detail,
    })
  }
  const facts: ReplayFact[] = [{ label: 'Identity', value: IDENTITY_TEXT[identity.source] }]
  if (identity.header) facts.push({ label: 'Session header', value: identity.header, mono: true })
  if (identity.conversation)
    facts.push({ label: 'Conversation key', value: words(identity.conversation) })
  if (phase) facts.push({ label: 'Phase', value: words(phase) })
  if (detail.memoryTurns !== undefined)
    facts.push({ label: 'Turns in memory', value: String(detail.memoryTurns) })
  if (detail.switches !== undefined)
    facts.push({ label: 'Switches so far', value: String(detail.switches) })
  if (detail.idleSeconds !== undefined)
    facts.push({ label: 'Idle before', value: `${Math.round(detail.idleSeconds)} s` })
  if (detail.held) facts.push({ label: 'Step held', value: stepText(detail.held), mono: true })
  if (detail.instruction !== undefined)
    facts.push({ label: 'Instruction', value: `#${detail.instruction}` })
  if (detail.backend) facts.push({ label: 'Memory backend', value: detail.backend })
  if (detail.status) facts.push({ label: 'Memory status', value: words(detail.status) })
  if (detail.read) facts.push({ label: 'Memory read', value: words(detail.read) })
  const known = Boolean(policy || protection || utility || detail.read)
  return stage('memory', record, {
    state: known ? 'ran' : 'unrecorded',
    tone: detail.read === 'error' ? 'warning' : 'neutral',
    headline:
      detail.read === 'error'
        ? 'memory read failed'
        : detail.held
          ? `holds ${shortModel(detail.held.model)}`
          : detail.toolLoop
            ? 'tool loop'
            : detail.read === 'miss'
              ? 'no memory yet'
              : known
                ? 'new session state'
                : IDENTITY_TEXT[identity.source],
    why: known ? undefined : 'This record carries no session policy or protection state.',
    facts,
    detail,
  })
}

// ---------------------------------------------------------------- signals

const SIGNAL_FAMILIES_SHOWN = new Set([
  'domain',
  'fact_check',
  'user_feedback',
  'turn_relation',
  'language',
  'context',
  'complexity',
  'modality',
  'authz',
  'jailbreak',
  'safety',
  'pii',
  'conversation',
  'metadata',
  'input_modality',
  'agent',
])

function questionState(error: string): QuestionState {
  return error.includes('timeout') ? 'timeout' : 'failed'
}

export function questionsOf(record: ReplayRecord): QuestionDetail[] {
  const errors = record.route_diagnostics?.signal_errors ?? {}
  const answered = systemOneAnswers(record.signal_values, record.signal_confidences)
  const questions = new Map<string, QuestionDetail>()
  for (const answer of answered) {
    const options =
      answer.kind === 'choice' || answer.kind === 'labels'
        ? answer.options.map(({ key, probability }) => ({ key, p: probability }))
        : [{ key: answer.kind === 'score' ? 'level' : 'p', p: answer.value }]
    const top = options.reduce<{ key: string; p: number } | undefined>(
      (best, one) => (!best || one.p > best.p ? one : best),
      undefined,
    )
    questions.set(answer.question, { rule: answer.question, state: 'answered', options, top })
  }
  for (const [name, error] of Object.entries(errors)) {
    if (!name.startsWith('systemone:')) continue
    const rule = name.slice('systemone:'.length)
    const known = questions.get(rule)
    questions.set(rule, { ...(known ?? { rule, options: [] }), state: questionState(error), error })
  }
  for (const [rule, reason] of Object.entries(record.route_diagnostics?.skipped_questions ?? {})) {
    if (!questions.has(rule)) questions.set(rule, { rule, state: 'skipped', options: [], reason })
  }
  return [...questions.values()].sort((left, right) => left.rule.localeCompare(right.rule))
}

function signalsStage(record: ReplayRecord | undefined, kind: RequestKind): ReplayStage<'signals'> {
  const empty: SignalsDetail = { questions: [], keywords: [], families: [], errors: [] }
  if (!record) {
    return stage('signals', record, {
      state: 'unrecorded',
      tone: 'neutral',
      headline: 'loading…',
      facts: [],
      detail: empty,
    })
  }
  const utility = utilityOf(record)
  const questions = questionsOf(record)
  const keywords = [...(record.signals?.keyword ?? [])]
  const families = Object.entries(record.signals ?? {})
    .filter(([family, values]) => SIGNAL_FAMILIES_SHOWN.has(family) && (values?.length ?? 0) > 0)
    .map(([family, values]) => ({ family, values: [...(values ?? [])] }))
  const errors = Object.entries(record.route_diagnostics?.signal_errors ?? {})
    .filter(([name]) => !name.startsWith('systemone:'))
    .map(([name, error]) => ({ name, error }))
  const detail: SignalsDetail = {
    questions,
    keywords,
    families,
    errors,
    evidence: utility?.evidence,
    fallbackCause: utility?.fallback ? (utility.fallback_cause ?? 'fallback') : undefined,
  }
  const answered = questions.filter((one) => one.state === 'answered').length
  const timedOut = questions.filter((one) => one.state === 'timeout').length
  const failed = questions.filter((one) => one.state === 'failed').length
  const skipped = questions.filter((one) => one.state === 'skipped')
  const nothing =
    questions.length === skipped.length && keywords.length === 0 && families.length === 0
  const notAsked = skipped.length
    ? [
        {
          label: 'Not asked',
          value: skipped.map((one) => `${one.rule} (${words(one.reason ?? 'skipped')})`).join(', '),
          mono: true,
        },
      ]
    : []
  if (isHeldToolTurn(record) && nothing) {
    return stage('signals', record, {
      state: 'skipped',
      tone: 'neutral',
      headline: 'held tool turn',
      why: 'The Router held this tool turn on its instruction’s route, so it asked no questions.',
      facts: notAsked,
      detail,
    })
  }
  if (nothing && kind === 'tool') {
    return stage('signals', record, {
      state: 'skipped',
      tone: 'neutral',
      headline: 'no signals read',
      why: 'No signal matched or was asked on this tool turn.',
      facts: notAsked,
      detail,
    })
  }
  const parts: string[] = []
  if (answered) parts.push(`${answered} answered`)
  if (timedOut) parts.push(`${timedOut} timed out`)
  if (failed) parts.push(`${failed} failed`)
  if (skipped.length) parts.push(`${skipped.length} not asked`)
  if (keywords.length) parts.push(`${keywords.length} cue${keywords.length === 1 ? '' : 's'}`)
  if (!parts.length && families.length) parts.push(`${families.length} signal families`)
  const facts: ReplayFact[] = []
  if (detail.fallbackCause)
    facts.push({ label: 'Answers fell back', value: words(detail.fallbackCause) })
  for (const error of errors)
    facts.push({ label: error.name, value: words(error.error), mono: true })
  facts.push(...notAsked)
  return stage('signals', record, {
    state: nothing ? 'unrecorded' : 'ran',
    tone: timedOut || failed || detail.fallbackCause === 'unavailable' ? 'warning' : 'neutral',
    headline: parts.join(' · ') || 'none matched',
    why: nothing ? 'The record carries no signal for this request.' : undefined,
    facts,
    detail,
  })
}

// ---------------------------------------------------------------- decision

function decisionStage(record: ReplayRecord | undefined): ReplayStage<'decision'> {
  const ranking = record?.route_diagnostics?.decision_ranking
  const detail: DecisionDetail = {
    name: record?.decision,
    recipe: record?.recipe,
    tier: record?.decision_tier,
    priority: record?.decision_priority,
    confidence:
      record?.confidence_score_available && typeof record.confidence_score === 'number'
        ? record.confidence_score
        : undefined,
    strategy: ranking?.strategy,
    decidedBy: ranking?.decided_by,
    candidates: ranking?.candidates,
    runnerUp: ranking?.runner_up,
    held: record ? isHeldToolTurn(record) : false,
  }
  if (!record) {
    return stage('decision', record, {
      state: 'unrecorded',
      tone: 'neutral',
      headline: 'loading…',
      facts: [],
      detail,
    })
  }
  const facts: ReplayFact[] = []
  if (detail.recipe) facts.push({ label: 'Recipe', value: detail.recipe, mono: true })
  if (detail.tier !== undefined) facts.push({ label: 'Tier', value: String(detail.tier) })
  if (detail.priority !== undefined)
    facts.push({ label: 'Priority', value: String(detail.priority) })
  if (detail.confidence !== undefined)
    facts.push({ label: 'Confidence', value: num(detail.confidence, 3) })
  if (detail.strategy) facts.push({ label: 'Ranking', value: words(detail.strategy) })
  if (detail.decidedBy) facts.push({ label: 'Decided by', value: words(detail.decidedBy) })
  if (detail.candidates !== undefined)
    facts.push({ label: 'Decisions matched', value: String(detail.candidates) })
  if (detail.runnerUp) facts.push({ label: 'Runner-up', value: detail.runnerUp, mono: true })
  if (!detail.name) {
    return stage('decision', record, {
      state: 'ran',
      tone: 'neutral',
      headline: 'no decision matched',
      facts,
      detail,
    })
  }
  return stage('decision', record, {
    state: 'ran',
    tone: detail.held ? 'accent' : 'neutral',
    headline: detail.held ? `held · ${detail.name}` : detail.name,
    facts,
    detail,
  })
}

// ---------------------------------------------------------------- session policy

function policyStage(record: ReplayRecord | undefined): ReplayStage<'policy'> {
  const utility = utilityOf(record)
  const diagnostics = record?.route_diagnostics
  const protection = {
    action: diagnostics?.session_action,
    reason: diagnostics?.session_reason,
    hardLock: diagnostics?.hard_lock_reason,
  }
  const actions: PolicyAction[] = Object.entries(utility?.actions ?? {})
    .map(([action, terms]) => ({ action, step: utility?.steps?.[action], terms }))
    .sort((left, right) => right.terms.u - left.terms.u)
  const detail: PolicyDetail = {
    mode: utility?.mode ?? record?.session_policy?.mode,
    applied: utility?.applied,
    applyReason: utility?.apply_reason,
    chosen: utility?.chosen,
    runnerUp: utility?.runner_up,
    margin: utility?.margin,
    rule: utility?.rule,
    valueUsd: utility?.value_usd,
    calibration: utility?.calibration_id,
    held: utility?.held,
    actions,
    gate: utility?.fresh_gate,
    protection,
  }
  if (!record) {
    return stage('policy', record, {
      state: 'unrecorded',
      tone: 'neutral',
      headline: 'loading…',
      facts: [],
      detail,
    })
  }
  if (policyHidden(record)) {
    return stage('policy', record, {
      state: 'hidden',
      tone: 'neutral',
      headline: 'hidden for your role',
      why: 'Session policy details are shown to roles that can view routing flow details.',
      facts: [],
      detail,
    })
  }
  const hardLock = protection.action === 'hard_lock'
  const facts: ReplayFact[] = []
  if (detail.mode) facts.push({ label: 'Mode', value: detail.mode })
  if (detail.chosen) facts.push({ label: 'Chosen', value: words(detail.chosen) })
  if (detail.runnerUp) facts.push({ label: 'Runner-up', value: words(detail.runnerUp) })
  if (detail.margin !== undefined)
    facts.push({ label: 'Margin', value: `$${num(detail.margin)}`, mono: true })
  if (detail.rule) facts.push({ label: 'Rule fired', value: words(detail.rule) })
  if (detail.applied !== undefined || detail.applyReason)
    facts.push({
      label: 'Applied',
      value: detail.applied
        ? 'yes'
        : `no${detail.applyReason ? ` · ${words(detail.applyReason)}` : ''}`,
    })
  if (detail.valueUsd !== undefined)
    facts.push({ label: 'Instruction value', value: `$${num(detail.valueUsd)}` })
  if (detail.calibration)
    facts.push({ label: 'Calibration', value: detail.calibration, mono: true })
  if (protection.action && protection.action !== 'none')
    facts.push({ label: 'Protection', value: words(protection.action) })
  if (protection.reason) facts.push({ label: 'Protection reason', value: words(protection.reason) })
  if (protection.hardLock) facts.push({ label: 'Hard lock', value: words(protection.hardLock) })
  if (detail.gate) {
    facts.push({
      label: 'Fresh gate',
      value: `${detail.gate.mode} · ${detail.gate.pass ? 'pass' : 'no pass'} · score ${num(detail.gate.score)} vs ${num(detail.gate.threshold)}`,
    })
  }
  if (!utility && (!protection.action || protection.action === 'none')) {
    return stage('policy', record, {
      state: 'skipped',
      tone: 'neutral',
      headline: 'not scored',
      why: record.session_policy
        ? 'The session policy scored nothing here: the session held no step yet, or the decision has no ladder.'
        : 'No session policy ran for this request.',
      facts,
      detail,
    })
  }
  let headline: string
  if (hardLock)
    headline = `hard lock${protection.hardLock ? ` · ${words(protection.hardLock)}` : ''}`
  else if (detail.chosen) headline = `${detail.mode ?? 'observe'} · ${words(detail.chosen)}`
  else headline = words(protection.action ?? 'observed')
  return stage('policy', record, {
    state: 'ran',
    tone: hardLock ? 'accent' : detail.applied ? 'positive' : 'neutral',
    headline,
    facts,
    detail,
  })
}

// ---------------------------------------------------------------- selection

function selectionStage(record: ReplayRecord | undefined): ReplayStage<'selection'> {
  const diagnostics = record?.route_diagnostics
  const failover = record?.session_policy?.failover
  const previous = diagnostics?.previous_model
  // A fallback renames the record's selected_model to the model that answered;
  // the route keeps the model selection chose.
  const model = diagnostics?.selected_model || record?.selected_model
  // The record's effort is the served model's, so it says nothing of a routed model that failed.
  const served = !record?.selected_model || record.selected_model === model
  const detail: SelectionDetail = {
    method: record?.selection_method,
    model,
    effort: served ? record?.reasoning_effort : undefined,
    effortSource: served ? record?.reasoning_effort_source : undefined,
    ladderMove: record?.ladder_move,
    previous,
    proposal: diagnostics?.proposal_model,
    candidates: record?.session_policy?.candidate_models ?? [],
    switched: Boolean(previous && model && previous !== model),
    moved: failover?.moved,
  }
  if (!record) {
    return stage('selection', record, {
      state: 'unrecorded',
      tone: 'neutral',
      headline: 'loading…',
      facts: [],
      detail,
    })
  }
  const facts: ReplayFact[] = []
  if (detail.method) facts.push({ label: 'Method', value: words(detail.method) })
  if (model) facts.push({ label: 'Model', value: model, mono: true })
  if (detail.effort)
    facts.push({
      label: 'Effort',
      value: `${detail.effort}${detail.effortSource ? ` · ${words(detail.effortSource)}` : ''}`,
    })
  if (detail.ladderMove) facts.push({ label: 'Ladder move', value: words(detail.ladderMove) })
  if (previous) facts.push({ label: 'Previous model', value: previous, mono: true })
  if (detail.proposal && detail.proposal !== model)
    facts.push({ label: 'Proposed', value: detail.proposal, mono: true })
  if (detail.candidates.length)
    facts.push({ label: 'Candidates', value: detail.candidates.join(', '), mono: true })
  if (detail.moved)
    facts.push({
      label: 'Failover moved',
      value: `${detail.moved.from} → ${detail.moved.to} (off ${detail.moved.vendor})`,
      mono: true,
    })
  if (!model) {
    return stage('selection', record, {
      state: record.from_cache ? 'skipped' : 'ran',
      tone: 'neutral',
      headline: record.from_cache ? 'answered from cache' : 'no model selected',
      why: record.from_cache ? 'The semantic cache answered before a model was chosen.' : undefined,
      facts,
      detail,
    })
  }
  return stage('selection', record, {
    state: 'ran',
    tone: detail.moved ? 'warning' : detail.switched ? 'accent' : 'neutral',
    headline: `${shortModel(model)}${detail.effort ? ` · ${detail.effort}` : ''}${detail.switched ? ' · switch' : ''}`,
    facts,
    detail,
  })
}

// ---------------------------------------------------------------- upstream

/** The fallback audit's own fields: the same-model retry and the failover anchor. */
export function fallbackAuditOf(record: ReplayRecord): {
  retrySameModel: boolean
  anchor?: ReplayPolicyStep
  servedByFallback?: string
} {
  const metadata = record.outcomes?.find((outcome) => outcome.source === 'fallback')?.metadata ?? {}
  return {
    retrySameModel: metadata.retry_same_model === 'true',
    anchor: metadata.anchor_model
      ? { model: metadata.anchor_model, effort: metadata.anchor_effort || undefined }
      : undefined,
    servedByFallback: metadata.served_by_fallback || undefined,
  }
}

export function fallbackExecutionOf(record: ReplayRecord): ReplayFallbackExecution | undefined {
  for (const outcome of record.outcomes ?? []) {
    if (outcome.source !== 'fallback') continue
    const raw = outcome.metadata?.execution_record
    if (!raw) continue
    try {
      const parsed = JSON.parse(raw) as ReplayFallbackExecution
      if (Array.isArray(parsed.attempts)) return parsed
    } catch {
      return undefined
    }
  }
  return undefined
}

function upstreamStage(record: ReplayRecord | undefined): ReplayStage<'upstream'> {
  const failover = record?.session_policy?.failover
  const timing = record?.route_diagnostics?.stage_timings?.upstream
  const execution = record ? fallbackExecutionOf(record) : undefined
  const audit = record
    ? fallbackAuditOf(record)
    : { retrySameModel: false, anchor: undefined, servedByFallback: undefined }
  const served = execution?.selected_model
  const attempts: UpstreamAttempt[] = execution
    ? execution.attempts.map((attempt, at, all) => ({
        ordinal: attempt.ordinal,
        model: attempt.model,
        retry: audit.retrySameModel && at > 0 && all[at - 1].model === attempt.model,
        backend: attempt.backend,
        publisher: attempt.publisher,
        status: attempt.status_code,
        trigger: attempt.trigger_class,
        retryable: attempt.retryable,
        ms: typeof attempt.duration_ns === 'number' ? attempt.duration_ns / 1e6 : undefined,
        served:
          execution.final_status === 'succeeded' &&
          attempt.model === served &&
          attempt.status_code > 0 &&
          attempt.status_code < 400,
      }))
    : record?.selected_model && !record.from_cache
      ? [
          {
            ordinal: 1,
            model: record.selected_model,
            status: record.response_status ?? 0,
            served: record.lifecycle_state === 'completed',
          },
        ]
      : []
  const detail: UpstreamDetail = {
    attempts,
    finalStatus: execution?.final_status,
    status: record?.response_status,
    lifecycle: record?.lifecycle_state,
    terminal: record?.terminal_reason,
    ms: record?.duration_ms,
    ttfbMs:
      timing?.first_byte_ms !== undefined ? timing.first_byte_ms - timing.start_ms : undefined,
    ttftMs:
      timing?.first_token_ms !== undefined ? timing.first_token_ms - timing.start_ms : undefined,
    anchor: audit.anchor,
    servedByFallback: audit.servedByFallback,
    retrySameModel: audit.retrySameModel,
    streaming: Boolean(record?.streaming),
    fromCache: Boolean(record?.from_cache),
    avoided: (failover?.avoided ?? []).map((one) => ({
      vendor: one.v,
      until: one.until,
      status: one.s,
    })),
    reordered: Boolean(failover?.reordered),
  }
  if (!record) {
    return stage('upstream', record, {
      state: 'unrecorded',
      tone: 'neutral',
      headline: 'loading…',
      facts: [],
      detail,
    })
  }
  const facts: ReplayFact[] = []
  if (detail.status) facts.push({ label: 'Status', value: String(detail.status) })
  if (detail.lifecycle) facts.push({ label: 'Lifecycle', value: words(detail.lifecycle) })
  if (detail.terminal) facts.push({ label: 'Ended by', value: words(detail.terminal) })
  if (detail.streaming) facts.push({ label: 'Streaming', value: 'yes' })
  if (detail.ms !== undefined)
    facts.push({ label: 'Request, end to end', value: `${num(detail.ms, 1)} ms` })
  if (detail.ttfbMs !== undefined)
    facts.push({ label: 'First byte after', value: `${num(detail.ttfbMs, 1)} ms` })
  if (detail.ttftMs !== undefined)
    facts.push({ label: 'First token after', value: `${num(detail.ttftMs, 1)} ms` })
  if (detail.retrySameModel) facts.push({ label: 'Same-model retry', value: 'yes' })
  if (detail.servedByFallback)
    facts.push({ label: 'Served by fallback', value: detail.servedByFallback, mono: true })
  if (detail.anchor)
    facts.push({ label: 'Anchor kept', value: stepText(detail.anchor), mono: true })
  if (execution?.final_status)
    facts.push({ label: 'Fallback chain', value: words(execution.final_status) })
  if (detail.reordered)
    facts.push({ label: 'Failover', value: 'fallback reordered to other vendors first' })
  for (const avoid of detail.avoided)
    facts.push({
      label: 'Keeps off',
      value: `${avoid.vendor}${avoid.status ? ` after ${avoid.status}` : ''} until ${new Date(avoid.until * 1000).toLocaleTimeString()}`,
    })
  if (detail.fromCache) {
    return stage('upstream', record, {
      state: 'skipped',
      tone: 'positive',
      headline: 'cache hit',
      why: 'The semantic cache answered; no model was called.',
      facts,
      detail,
    })
  }
  if (!attempts.length) {
    return stage('upstream', record, {
      state: 'skipped',
      tone: 'neutral',
      headline: record.response_status
        ? `answered ${record.response_status} by the Router`
        : 'no upstream call',
      why: 'The Router answered this request itself.',
      facts,
      detail,
    })
  }
  const failedAttempts = attempts.filter((one) => one.status >= 400 || one.status === 0).length
  const failed = record.lifecycle_state === 'failed' || record.lifecycle_state === 'aborted'
  const fellBack = Boolean(execution && execution.attempts.length > 1)
  const chain = execution?.total_duration_ns ? execution.total_duration_ns / 1e6 : undefined
  return stage('upstream', record, {
    ms: chain ?? record.duration_ms,
    clock: chain !== undefined ? 'attempts' : 'end_to_end',
    state: 'ran',
    tone: failed ? 'negative' : fellBack || failedAttempts ? 'warning' : 'positive',
    headline: fellBack
      ? `${audit.retrySameModel && attempts.every((one) => one.model === attempts[0].model) ? 'retried' : `${attempts.length} attempts`} · ${failed ? 'failed' : `served by ${shortModel(served ?? attempts[attempts.length - 1].model)}`}`
      : failed
        ? `${words(record.lifecycle_state ?? 'failed')}${record.response_status ? ` · ${record.response_status}` : ''}`
        : `${record.response_status ?? 200} · ${shortModel(attempts[0].model)}`,
    facts,
    detail,
  })
}

// ---------------------------------------------------------------- response

function responseStage(record: ReplayRecord | undefined): ReplayStage<'response'> {
  const accounting = record?.cost_accounting
  const cache = record?.provider_cache
  const detail: ResponseDetail = {
    prompt: record?.prompt_tokens,
    completion: record?.completion_tokens,
    cacheRead: cache?.cache_read?.tokens ?? record?.cached_prompt_tokens,
    cacheWrite: cache?.cache_write?.tokens ?? record?.cache_write_tokens,
    cost: record?.actual_cost,
    currency: record?.currency,
    pricing: accounting?.pricing_source,
    cacheSavings: cache?.cache_savings,
    providerCache: cache,
    routerCalls: (accounting?.router_calls ?? []).map((call) => ({
      kind: call.kind,
      model: call.model,
      calls: call.calls,
      cost: call.cost,
      currency: call.currency,
    })),
  }
  if (!record) {
    return stage('response', record, {
      state: 'unrecorded',
      tone: 'neutral',
      headline: 'loading…',
      facts: [],
      detail,
    })
  }
  const facts: ReplayFact[] = []
  if (detail.prompt !== undefined)
    facts.push({ label: 'Input tokens', value: detail.prompt.toLocaleString() })
  if (detail.cacheRead !== undefined)
    facts.push({ label: 'Cache read', value: detail.cacheRead.toLocaleString() })
  if (detail.cacheWrite !== undefined)
    facts.push({ label: 'Cache write', value: detail.cacheWrite.toLocaleString() })
  if (detail.completion !== undefined)
    facts.push({ label: 'Output tokens', value: detail.completion.toLocaleString() })
  if (detail.cost !== undefined)
    facts.push({
      label: 'Cost',
      value: `${num(detail.cost, 6)} ${detail.currency ?? ''}`.trim(),
      mono: true,
    })
  if (detail.pricing) facts.push({ label: 'Priced from', value: words(detail.pricing) })
  if (detail.cacheSavings !== undefined)
    facts.push({ label: 'Cache saved', value: num(detail.cacheSavings, 6), mono: true })
  for (const call of detail.routerCalls)
    facts.push({
      label: `Router call · ${words(call.kind)}`,
      value: `${call.calls}×${call.model ? ` ${call.model}` : ''}${call.cost !== undefined ? ` · ${num(call.cost, 6)}` : ''}`,
      mono: true,
    })
  const hasUsage = detail.prompt !== undefined || detail.completion !== undefined
  if (!hasUsage && detail.cost === undefined) {
    const failed = record.lifecycle_state === 'failed' || record.lifecycle_state === 'aborted'
    return stage('response', record, {
      state: failed ? 'ran' : 'unrecorded',
      tone: failed ? 'negative' : 'neutral',
      headline: failed ? 'no answer' : 'no usage recorded',
      why: failed ? undefined : 'The record carries no token usage or cost.',
      facts,
      detail,
    })
  }
  const cached = detail.cacheRead && detail.prompt ? detail.cacheRead / detail.prompt : undefined
  return stage('response', record, {
    state: 'ran',
    tone: 'positive',
    headline: [
      detail.completion !== undefined ? `${compact(detail.completion)} out` : undefined,
      cached !== undefined ? `${percent(cached)} cached` : undefined,
    ]
      .filter(Boolean)
      .join(' · '),
    facts,
    detail,
  })
}

// ---------------------------------------------------------------- memory update

function updateStage(
  record: ReplayRecord | undefined,
  context: StageContext,
): ReplayStage<'update'> {
  const { kind, at } = context
  const utility = utilityOf(record)
  const execution = record ? fallbackExecutionOf(record) : undefined
  const segment = utility?.segment
  const segmentMove =
    segment === undefined
      ? undefined
      : context.previousSegment === segment
        ? 'continued'
        : context.seenSegments.has(segment)
          ? 'returned'
          : 'opened'
  const warm = new Map<string, number>()
  for (const one of context.recent) {
    const model = one.selected_model
    const time = Date.parse(one.timestamp)
    if (!model || !Number.isFinite(time) || one.lifecycle_state !== 'completed') continue
    const age = (at - time) / 1000
    if (age >= 0 && age <= CACHE_TTL_SECONDS)
      warm.set(model, Math.min(age, warm.get(model) ?? Infinity))
  }
  const audit = record ? fallbackAuditOf(record) : undefined
  const detail: UpdateDetail = {
    kind,
    write: record?.route_diagnostics?.stage_timings?.memory_update?.outcome,
    anchor: audit?.anchor,
    instruction: utility?.instr,
    segment,
    segmentMove,
    openerResolved: utility?.opener_resolved,
    served: record?.selected_model
      ? { model: record.selected_model, effort: record.reasoning_effort }
      : undefined,
    failedOver: Boolean(
      execution && execution.final_status === 'succeeded' && execution.attempts.length > 1,
    ),
    pWarm: utility?.evidence?.p_warm,
    warm: [...warm.entries()]
      .map(([model, ageSeconds]) => ({ model, ageSeconds }))
      .sort((left, right) => left.ageSeconds - right.ageSeconds),
  }
  if (!record) {
    return stage('update', record, {
      state: 'unrecorded',
      tone: 'neutral',
      headline: 'loading…',
      facts: [],
      detail,
    })
  }
  const facts: ReplayFact[] = []
  if (detail.instruction !== undefined)
    facts.push({ label: 'Instruction', value: `#${detail.instruction}` })
  if (segment !== undefined) facts.push({ label: 'Segment', value: `${segment} · ${segmentMove}` })
  if (detail.openerResolved !== undefined)
    facts.push({ label: 'Opener quoted', value: detail.openerResolved ? 'yes' : 'no' })
  if (detail.served)
    facts.push({ label: 'Step served', value: stepText(detail.served), mono: true })
  if (detail.failedOver) facts.push({ label: 'Served by', value: 'failover' })
  if (detail.pWarm !== undefined)
    facts.push({ label: 'P(warm) of the held step', value: num(detail.pWarm, 3) })
  for (const one of detail.warm)
    facts.push({
      label: 'Warm',
      value: `${one.model} · served ${Math.round(one.ageSeconds)} s before`,
      mono: true,
    })
  if (detail.write) facts.push({ label: 'Memory write', value: words(detail.write) })
  if (detail.anchor)
    facts.push({
      label: 'Anchor for the next instruction',
      value: stepText(detail.anchor),
      mono: true,
    })
  const ran =
    Boolean(utility) || kind === 'tool' || Boolean(record.session_policy) || Boolean(detail.write)
  if (!ran) {
    return stage('update', record, {
      state: 'unrecorded',
      tone: 'neutral',
      headline: 'no routing memory',
      why: 'The session policy keeps no routing memory for this request.',
      facts,
      detail,
    })
  }
  return stage('update', record, {
    state: 'ran',
    tone: detail.write === 'error' ? 'negative' : detail.failedOver ? 'warning' : 'neutral',
    headline:
      detail.write === 'error'
        ? 'memory write failed'
        : segment !== undefined
          ? `segment ${segment} · ${segmentMove}`
          : kind === 'tool'
            ? 'tool results counted'
            : 'step served',
    facts,
    detail,
  })
}

// ---------------------------------------------------------------- the request

/** The eight stages of one request, from its record and the session's records before it. */
export function buildStages(record: ReplayRecord | undefined, context: StageContext): ReplayStages {
  return {
    memory: memoryStage(record, context.sessionId, context.kind),
    signals: signalsStage(record, context.kind),
    decision: decisionStage(record),
    policy: policyStage(record),
    selection: selectionStage(record),
    upstream: upstreamStage(record),
    response: responseStage(record),
    update: updateStage(record, context),
  }
}

/** The session's requests in time order, one per call of its run. */
export function buildRequests(calls: RunCall[]): ReplayRequest[] {
  return [...calls]
    .map((call) => ({ call, at: Date.parse(call.timestamp) }))
    .sort((left, right) => left.at - right.at)
    .map(({ call, at }, index) => ({
      recordId: call.record_id,
      index,
      call,
      kind: requestKindOf(call),
      at,
    }))
}

/** The context request `index` is replayed in, from the records loaded before it. */
export function stageContext(
  sessionId: string,
  requests: ReplayRequest[],
  records: ReadonlyMap<string, ReplayRecord>,
  index: number,
): StageContext {
  const request = requests[index]
  const seenSegments = new Set<number>()
  let previousSegment: number | undefined
  const recent: ReplayRecord[] = []
  for (let earlier = 0; earlier < index; earlier += 1) {
    const record = records.get(requests[earlier].recordId)
    if (!record) continue
    const segment = utilityOf(record)?.segment
    if (segment !== undefined) {
      seenSegments.add(segment)
      previousSegment = segment
    }
    if ((request.at - requests[earlier].at) / 1000 <= CACHE_TTL_SECONDS) recent.push(record)
  }
  return { sessionId, kind: request.kind, at: request.at, previousSegment, seenSegments, recent }
}

// ---------------------------------------------------------------- text helpers

export function stepText(step: ReplayPolicyStep): string {
  return `${step.model}${step.effort ? ` · ${step.effort}` : ''}`
}

/** A model's name without its organisation prefix, for tight labels. */
export function shortModel(model: string): string {
  return model.replace(/^.*\//, '')
}

function compact(value: number): string {
  return value < 1000 ? String(value) : `${(value / 1000).toFixed(value < 10_000 ? 1 : 0)}k`
}
