// How the session replay's strip groups a session's requests: by the
// conversation the Router keyed each one on, and by each request's role in it.
// It reads hashes and ids only, and shows "Conversation N", never an id.

import type { ReplayRequest } from './insightsSessionReplayModel'
import type { ReplayRecord } from './insightsSessionReplayTypes'

export type ReplayRole = 'instruction' | 'tool' | 'subagent' | 'housekeeping'

export const ROLE_TEXT: Record<ReplayRole, string> = {
  instruction: 'Instruction',
  tool: 'Tool turn',
  subagent: 'Sub-agent',
  housekeeping: 'Housekeeping',
}

/** A request's role: an instruction, a turn of its tool loop, a sub-agent's task, or a harness's own call. */
export function roleOf(request: Pick<ReplayRequest, 'kind' | 'call'>): ReplayRole {
  if (request.kind === 'side') return 'housekeeping'
  if (request.kind === 'tool') return 'tool'
  return (request.call.agent || 'main') === 'main' ? 'instruction' : 'subagent'
}

/** How a conversation is known: an id the client sent, a key the Router derived, or only by its agent. */
export type ConversationSource = 'declared' | 'derived' | 'agent'

export interface StripLane {
  key: string
  /** "Conversation 2", "Housekeeping", "3 more", or an agent's name when no conversation key is known. */
  label: string
  /** Who speaks in it, such as "main agent" or "Sub-agent 1 · Explore", or what its calls are. */
  detail: string
  kind: 'conversation' | 'agent' | 'more' | 'housekeeping'
  source?: ConversationSource
}

export interface StripMark {
  lane: number
  role: ReplayRole
  /** The number of the request's conversation; none in the housekeeping lane or for an unknown one. */
  conversation?: number
  source: ConversationSource
  /** An instruction's place among its conversation's instructions, from 1. */
  turn?: number
  /** A tool turn's instruction, as a request index. */
  loopOf?: number
}

export function agentName(agent: string): string {
  return !agent || agent === 'main' ? 'Main agent' : agent.replace(/^subagent/, 'Sub-agent')
}

interface Keyed {
  key: string
  source: ConversationSource
}

/**
 * The conversation the Router keyed a record on: the session policy's
 * conversation hash, from a header, from the id a harness names in its
 * request (Antigravity's conversation) or derived from how the conversation
 * starts, else a conversation or thread id the client sent.
 */
export function conversationKey(record: ReplayRecord | undefined): Keyed | undefined {
  const conversation = record?.session_policy?.identity?.conversation
  if (conversation?.hash) {
    const source = conversation.source ?? ''
    const declared = (source.startsWith('header:') && source !== 'header:') || source === 'harness'
    return { key: `h:${conversation.hash}`, source: declared ? 'declared' : 'derived' }
  }
  if (record?.conversation_id) return { key: `c:${record.conversation_id}`, source: 'declared' }
  if (record?.thread_id) return { key: `t:${record.thread_id}`, source: 'declared' }
  return undefined
}

const HOUSEKEEPING_TEXT: Record<string, string> = {
  session_title: 'session title',
  compaction: 'compaction',
  auxiliary: 'auxiliary',
  workflow: 'workflow',
}

function housekeepingText(request: ReplayRequest): string {
  const { request_kind: kind, request_class: klass } = request.call
  return HOUSEKEEPING_TEXT[kind ?? ''] ?? HOUSEKEEPING_TEXT[klass ?? ''] ?? 'side call'
}

/**
 * The strip's lanes and each request's mark: a lane per conversation in the
 * order the session opened them, one shared lane for conversations that hold
 * only housekeeping calls (a session's title, say), and the conversations past
 * `maxLanes` in one more. A request whose record has not loaded joins its
 * agent's latest conversation, and an agent with none yet gets a lane by name.
 */
export function stripLayout(
  requests: ReplayRequest[],
  records: ReadonlyMap<string, ReplayRecord>,
  maxLanes = 5,
): { lanes: StripLane[]; marks: StripMark[] } {
  const roles = requests.map(roleOf)
  const latest = new Map<string, Keyed>()
  const keyed = requests.map((request, index): Keyed => {
    const agent = request.call.agent || 'main'
    const own = conversationKey(records.get(request.recordId))
    if (own && roles[index] !== 'housekeeping') latest.set(agent, own)
    return own ?? latest.get(agent) ?? { key: `a:${agent}`, source: 'agent' }
  })

  const members = new Map<string, number[]>()
  keyed.forEach(({ key }, index) => members.set(key, [...(members.get(key) ?? []), index]))
  const housekeeping = [...members]
    .filter(([, indexes]) => indexes.every((index) => roles[index] === 'housekeeping'))
    .map(([key]) => key)
  const conversations = [...members.keys()].filter((key) => !housekeeping.includes(key))
  const numbers = new Map<string, number>()
  for (const key of conversations) if (!key.startsWith('a:')) numbers.set(key, numbers.size + 1)

  const lanes: StripLane[] = []
  const laneOf = new Map<string, number>()
  const own = conversations.length > maxLanes ? maxLanes - 1 : conversations.length
  for (const key of conversations.slice(0, own)) {
    const first = requests[members.get(key)![0]]
    const agent = first.call.agent || 'main'
    const speaker =
      agent === 'main'
        ? 'main agent'
        : `${agentName(agent)}${first.call.agent_type ? ` · ${first.call.agent_type}` : ''}`
    laneOf.set(key, lanes.length)
    const number = numbers.get(key)
    lanes.push(
      number === undefined
        ? { key, label: agentName(agent), detail: '', kind: 'agent', source: 'agent' }
        : {
            key,
            label: `Conversation ${number}`,
            detail: speaker,
            kind: 'conversation',
            source: keyed[members.get(key)![0]].source,
          },
    )
  }
  const rest = conversations.slice(own)
  if (rest.length) {
    for (const key of rest) laneOf.set(key, lanes.length)
    lanes.push({ key: 'more', label: `${rest.length} more`, detail: 'conversations', kind: 'more' })
  }
  if (housekeeping.length) {
    const calls = new Set(
      housekeeping.flatMap((key) =>
        members.get(key)!.map((index) => housekeepingText(requests[index])),
      ),
    )
    for (const key of housekeeping) laneOf.set(key, lanes.length)
    lanes.push({
      key: 'housekeeping',
      label: 'Housekeeping',
      detail: [...calls].join(', '),
      kind: 'housekeeping',
    })
  }

  const turns = new Map<string, number>()
  const instruction = new Map<string, number>()
  const marks = requests.map((_, index): StripMark => {
    const { key, source } = keyed[index]
    const role = roles[index]
    const mark: StripMark = { lane: laneOf.get(key) ?? 0, role, source }
    if (numbers.has(key)) mark.conversation = numbers.get(key)
    if (role === 'instruction' || role === 'subagent') {
      mark.turn = (turns.get(key) ?? 0) + 1
      turns.set(key, mark.turn)
      instruction.set(key, index)
    } else if (role === 'tool' && instruction.has(key)) {
      mark.loopOf = instruction.get(key)
    }
    return mark
  })
  return { lanes, marks }
}

/** The lanes the strip draws for the requests `from` to `to`: those that hold one, in the layout's order. */
export function windowLanes(
  layout: { lanes: StripLane[]; marks: StripMark[] },
  from: number,
  to: number,
): { lanes: StripLane[]; laneOf: Map<number, number> } {
  const used = new Set(layout.marks.slice(from, to).map((mark) => mark.lane))
  const lanes: StripLane[] = []
  const laneOf = new Map<number, number>()
  layout.lanes.forEach((lane, index) => {
    if (!used.has(index)) return
    laneOf.set(index, lanes.length)
    lanes.push(lane)
  })
  return { lanes, laneOf }
}

/** Where a request sits, as a sentence: "Conversation 1, turn 2", "Conversation 1, turn 2's tool loop", "housekeeping". */
export function placeText(mark: StripMark, marks: StripMark[]): string {
  const conversation =
    mark.conversation !== undefined ? `Conversation ${mark.conversation}` : undefined
  if (mark.role === 'housekeeping')
    return conversation ? `${conversation}, housekeeping` : 'housekeeping'
  if (mark.turn !== undefined) return [conversation, `turn ${mark.turn}`].filter(Boolean).join(', ')
  const turn = mark.loopOf !== undefined ? marks[mark.loopOf]?.turn : undefined
  if (turn !== undefined)
    return [conversation, `turn ${turn}’s tool loop`].filter(Boolean).join(', ')
  return conversation ?? 'tool loop'
}

/**
 * What the strip's memory lane can show: the routing memory's task segments,
 * or why there are none. The dashboard empties a record's session policy for
 * roles that may not view routing flow details; a Router that runs no session
 * policy records none, and one that doesn't score these requests records no
 * segment.
 */
export type MemoryLane = 'segments' | 'loading' | 'hidden' | 'off' | 'unscored'

export function memoryLane(
  requests: ReplayRequest[],
  records: ReadonlyMap<string, ReplayRecord>,
  segments: { segment?: number }[],
): MemoryLane {
  if (segments.some((mark) => mark.segment !== undefined)) return 'segments'
  const loaded = requests.flatMap((request) => {
    const record = records.get(request.recordId)
    return record ? [record] : []
  })
  if (!loaded.length) return 'loading'
  if (loaded.some((record) => record.session_policy && !Object.keys(record.session_policy).length))
    return 'hidden'
  if (loaded.every((record) => !record.session_policy)) return 'off'
  return 'unscored'
}
